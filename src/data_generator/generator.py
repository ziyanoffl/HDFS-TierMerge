import os
import json
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import uuid
import hashlib
from dataclasses import dataclass
from faker import Faker

@dataclass
class FileMetadata:
    """Metadata for a generated small file."""
    file_id: str
    size_bytes: int
    created_time: datetime
    last_accessed: datetime
    directory_path: str
    file_type: str
    access_pattern: str  # 'hot', 'warm', 'cold'
    content_hash: str
    source_app: str
    sensor_id: str = None

class SyntheticDataGenerator:
    """Generates realistic IoT/telemetry small file datasets."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.faker = Faker()
        self.access_patterns = ['hot', 'warm', 'cold']
        self.file_types = ['json', 'csv', 'log', 'parquet', 'avro']
        self.sensor_types = ['temperature', 'humidity', 'pressure', 'motion', 'gps']
        self.applications = ['iot_gateway', 'mobile_app', 'web_server', 'edge_device']
        
    def generate_time_series_files(self, num_files: int) -> List[FileMetadata]:
        """Generate time-series structured files."""
        files = []
        start_date = datetime.now() - timedelta(days=self.config['simulation']['time_periods'])
        
        for i in range(num_files):
            # Determine access pattern based on configured ratios
            pattern = self._select_access_pattern()
            
            # Generate file size within specified range
            size_range = self.config['simulation']['file_size_range']
            file_size = random.randint(size_range[0], size_range[1])
            
            # Create timestamp with realistic distribution
            time_offset = self._generate_time_offset(pattern, start_date)
            file_time = start_date + timedelta(hours=time_offset)
            
            # Generate directory structure
            dir_path = self._generate_directory_path(file_time)
            
            # Create file metadata
            file_metadata = FileMetadata(
                file_id=str(uuid.uuid4()),
                size_bytes=file_size,
                created_time=file_time,
                last_accessed=file_time,
                directory_path=dir_path,
                file_type=random.choice(self.file_types),
                access_pattern=pattern,
                content_hash=self._generate_content_hash(),
                source_app=random.choice(self.applications),
                sensor_id=f"sensor_{random.randint(1, 1000)}"
            )
            
            files.append(file_metadata)
            
        return files
    
    def _select_access_pattern(self) -> str:
        """Select access pattern based on configured ratios."""
        rand = random.random()
        ratios = [
            self.config['simulation']['hot_files_ratio'],
            self.config['simulation']['warm_files_ratio'],
            self.config['simulation']['cold_files_ratio']
        ]
        
        if rand < ratios[0]:
            return 'hot'
        elif rand < ratios[0] + ratios[1]:
            return 'warm'
        else:
            return 'cold'
    
    def _generate_time_offset(self, pattern: str, start_date: datetime) -> int:
        """Generate time offset based on access pattern."""
        total_hours = self.config['simulation']['time_periods'] * 24
        
        if pattern == 'hot':
            # Hot files are recent and frequently accessed
            return random.randint(total_hours - 24, total_hours)
        elif pattern == 'warm':
            # Warm files from last week
            return random.randint(total_hours - 168, total_hours)
        else:
            # Cold files can be from any time
            return random.randint(0, total_hours)
    
    def _generate_directory_path(self, timestamp: datetime) -> str:
        """Generate HDFS-style directory path."""
        partitions = self.config['simulation']['partitions']
        path_parts = []
        
        for partition in partitions:
            if partition == 'year':
                path_parts.append(f"year={timestamp.year}")
            elif partition == 'month':
                path_parts.append(f"month={timestamp.month:02d}")
            elif partition == 'day':
                path_parts.append(f"day={timestamp.day:02d}")
            elif partition == 'hour':
                path_parts.append(f"hour={timestamp.hour:02d}")
        
        return "/".join(path_parts)
    
    def _generate_content_hash(self) -> str:
        """Generate a content hash for similarity detection."""
        return hashlib.md5(str(uuid.uuid4()).encode()).hexdigest()[:16]
    
    def simulate_access_patterns(self, files: List[FileMetadata]) -> pd.DataFrame:
        """Simulate access patterns over time."""
        access_logs = []
        
        for file in files:
            # Base access frequency based on pattern
            if file.access_pattern == 'hot':
                access_count = random.randint(50, 200)
                access_interval = random.randint(1, 6)  # Hours between accesses
            elif file.access_pattern == 'warm':
                access_count = random.randint(10, 50)
                access_interval = random.randint(12, 72)  # Hours
            else:
                access_count = random.randint(1, 5)
                access_interval = random.randint(168, 720)  # Hours
            
            # Generate access timestamps
            current_time = file.created_time
            for _ in range(access_count):
                current_time += timedelta(hours=random.randint(1, access_interval))
                if current_time > datetime.now():
                    break
                    
                access_logs.append({
                    'file_id': file.file_id,
                    'access_time': current_time,
                    'access_type': random.choice(['read', 'write', 'scan']),
                    'user_id': f"user_{random.randint(1, 100)}",
                    'query_id': f"query_{random.randint(1, 1000)}"
                })
        
        return pd.DataFrame(access_logs)
