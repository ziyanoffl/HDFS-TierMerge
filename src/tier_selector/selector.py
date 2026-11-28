import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum

class StorageTier(Enum):
    NVMe_SSD = "nvme"
    SATA_SSD = "ssd"
    HDD = "hdd"

@dataclass
class TierCostModel:
    """Cost model for storage tiers."""
    name: str
    cost_per_gb_per_month: float
    iops: int
    latency_ms: float
    capacity_gb: float
    energy_cost_per_gb: float = 0.0

class TierSelector:
    """Selects optimal storage tier for batches."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.tiers = self._initialize_tiers()
        
    def _initialize_tiers(self) -> Dict[str, TierCostModel]:
        """Initialize storage tiers from config."""
        tiers_config = self.config['storage_tiers']
        tiers = {}
        
        for tier_key, tier_config in tiers_config.items():
            tiers[tier_key] = TierCostModel(
                name=tier_config['name'],
                cost_per_gb_per_month=tier_config['cost_per_gb'],
                iops=tier_config['iops'],
                latency_ms=tier_config['latency_ms'],
                capacity_gb=float('inf')  # Assume unlimited for simulation
            )
        
        return tiers
    
    def select_optimal_tier(self, 
                          batch, 
                          access_predictions: pd.DataFrame,
                          current_usage: Dict[str, float] = None) -> Tuple[str, float]:
        """Select optimal tier for a batch."""
        if current_usage is None:
            current_usage = {tier: 0.0 for tier in self.tiers.keys()}
        
        # Calculate access probability and frequency
        batch_files = access_predictions[access_predictions['file_id'].isin(batch.file_ids)]
        
        if len(batch_files) == 0:
            # Default to HDD if no access data
            return 'hdd', self.tiers['hdd'].cost_per_gb_per_month
        
        # Calculate expected access characteristics
        avg_access_prob = batch_files['probability_hot'].mean() if batch.predicted_pattern == 'hot' else \
                         batch_files['probability_warm'].mean() if batch.predicted_pattern == 'warm' else \
                         batch_files['probability_cold'].mean()
        
        avg_confidence = batch_files['confidence'].mean()
        
        # Size in GB
        batch_size_gb = batch.total_size / (1024 ** 3)
        
        # Calculate cost-benefit for each tier
        tier_scores = {}
        
        for tier_key, tier in self.tiers.items():
            # Calculate storage cost
            storage_cost = batch_size_gb * tier.cost_per_gb_per_month
            
            # Calculate performance benefit (inverse of latency)
            performance_benefit = (1 / tier.latency_ms) * avg_access_prob
            
            # Calculate IOPS capacity utilization
            expected_iops = avg_access_prob * 1000  # Simplified model
            iops_utilization = expected_iops / tier.iops if tier.iops > 0 else 0
            
            # Capacity constraint
            capacity_available = tier.capacity_gb - current_usage.get(tier_key, 0)
            capacity_penalty = max(0, batch_size_gb - capacity_available) * 1000
            
            # Calculate total score (lower is better)
            score = (storage_cost * 0.4 +  # 40% weight to cost
                    (1 / performance_benefit) * 0.3 +  # 30% weight to performance
                    iops_utilization * 0.2 +  # 20% weight to utilization
                    capacity_penalty * 0.1)  # 10% weight to capacity
            
            tier_scores[tier_key] = {
                'score': score,
                'storage_cost': storage_cost,
                'performance_benefit': performance_benefit,
                'iops_utilization': iops_utilization
            }
        
        # Select tier with minimum score
        optimal_tier = min(tier_scores.items(), key=lambda x: x[1]['score'])[0]
        
        return optimal_tier, tier_scores[optimal_tier]['storage_cost']
    
    def calculate_cost_savings(self, 
                             batches: List,
                             access_predictions: pd.DataFrame) -> Dict:
        """Calculate potential cost savings from tier-aware placement."""
        total_cost_unoptimized = 0.0
        total_cost_optimized = 0.0
        tier_placements = {}
        
        # Track current usage
        current_usage = {tier: 0.0 for tier in self.tiers.keys()}
        
        for batch in batches:
            # Unoptimized: put everything on SSD (common naive approach)
            unoptimized_cost = (batch.total_size / (1024 ** 3)) * self.tiers['ssd'].cost_per_gb_per_month
            total_cost_unoptimized += unoptimized_cost
            
            # Optimized: tier-aware placement
            optimal_tier, optimized_cost = self.select_optimal_tier(
                batch, access_predictions, current_usage
            )
            total_cost_optimized += optimized_cost
            
            # Update tier usage
            batch_size_gb = batch.total_size / (1024 ** 3)
            current_usage[optimal_tier] += batch_size_gb
            
            # Track placement
            tier_placements.setdefault(optimal_tier, []).append(batch.batch_id)
        
        # Calculate savings
        cost_savings = total_cost_unoptimized - total_cost_optimized
        savings_percentage = (cost_savings / total_cost_unoptimized) * 100 if total_cost_unoptimized > 0 else 0
        
        return {
            'total_cost_unoptimized': total_cost_unoptimized,
            'total_cost_optimized': total_cost_optimized,
            'cost_savings': cost_savings,
            'savings_percentage': savings_percentage,
            'tier_placements': tier_placements,
            'tier_utilization': current_usage
        }
    
    def generate_tiering_policy(self, batches: List, access_predictions: pd.DataFrame) -> pd.DataFrame:
        """Generate tiering policy for all batches."""
        policies = []
        
        for batch in batches:
            optimal_tier, _ = self.select_optimal_tier(batch, access_predictions)
            
            policies.append({
                'batch_id': batch.batch_id,
                'file_count': len(batch.file_ids),
                'total_size_mb': batch.total_size / (1024 * 1024),
                'predicted_pattern': batch.predicted_pattern,
                'recommended_tier': optimal_tier,
                'tier_name': self.tiers[optimal_tier].name,
                'estimated_cost_per_month': (batch.total_size / (1024 ** 3)) * 
                                          self.tiers[optimal_tier].cost_per_gb_per_month,
                'similarity_score': batch.similarity_score,
                'access_correlation': batch.access_correlation
            })
        
        return pd.DataFrame(policies)
