"""
Obstacle Avoidance System for TurtleBot4
Uses LiDAR scan data for dynamic obstacle detection and avoidance
"""

import numpy as np
import math

class ObstacleAvoidance:
    def __init__(self, 
                 safe_distance=0.5,      # Minimum safe distance (meters)
                 warning_distance=0.8,   # Warning zone (meters)
                 scan_angle_range=60):   # Degrees to check in front (±30°)
        """
        Initialize obstacle avoidance system
        
        Args:
            safe_distance: Stop if obstacle closer than this
            warning_distance: Slow down if obstacle in this range
            scan_angle_range: Total angle to monitor (centered on front)
        """
        self.safe_distance = safe_distance
        self.warning_distance = warning_distance
        self.scan_angle_range = math.radians(scan_angle_range)
        
        # Sector division for intelligent avoidance
        self.num_sectors = 5  # Left, Left-Center, Center, Right-Center, Right
        
        # Avoidance gains
        self.avoidance_gain = 1.5  # How aggressively to avoid
    
    def process_scan(self, scan_msg):
        """
        Process LiDAR scan and detect obstacles
        
        Args:
            scan_msg: LaserScan message
        
        Returns:
            obstacle_info: dict with:
                - has_obstacle: bool
                - min_distance: float (closest obstacle)
                - clear_direction: 'left', 'right', 'center', or None
                - sector_distances: list of distances per sector
        """
        ranges = np.array(scan_msg.ranges)
        angle_min = scan_msg.angle_min
        angle_increment = scan_msg.angle_increment
        
        # Replace inf and 0 with max range
        ranges = np.where(np.isinf(ranges) | (ranges == 0), scan_msg.range_max, ranges)
        
        # Calculate angles for each point
        angles = angle_min + np.arange(len(ranges)) * angle_increment
        
        # Focus on front sector (±30° from front = 0°)
        front_mask = np.abs(angles) < (self.scan_angle_range / 2)
        front_ranges = ranges[front_mask]
        front_angles = angles[front_mask]
        
        if len(front_ranges) == 0:
            return {
                'has_obstacle': False,
                'min_distance': float('inf'),
                'clear_direction': 'center',
                'sector_distances': [float('inf')] * self.num_sectors
            }
        
        # Find minimum distance in front
        min_distance = np.min(front_ranges)
        
        # Divide front sector into sub-sectors for intelligent avoidance
        sector_distances = self._compute_sector_distances(front_angles, front_ranges)
        
        # Determine if obstacle is present
        has_obstacle = min_distance < self.warning_distance
        
        # Find clearest direction
        clear_direction = self._find_clear_direction(sector_distances)
        
        return {
            'has_obstacle': has_obstacle,
            'min_distance': min_distance,
            'clear_direction': clear_direction,
            'sector_distances': sector_distances,
            'is_critical': min_distance < self.safe_distance
        }
    
    def _compute_sector_distances(self, angles, ranges):
        """
        Divide scan into sectors and find minimum distance in each
        Returns: [left, left-center, center, right-center, right]
        """
        sector_width = self.scan_angle_range / self.num_sectors
        sector_distances = []
        
        for i in range(self.num_sectors):
            # Sector boundaries
            sector_min = -self.scan_angle_range/2 + i * sector_width
            sector_max = sector_min + sector_width
            
            # Find points in this sector
            sector_mask = (angles >= sector_min) & (angles < sector_max)
            sector_ranges = ranges[sector_mask]
            
            if len(sector_ranges) > 0:
                sector_distances.append(np.min(sector_ranges))
            else:
                sector_distances.append(float('inf'))
        
        return sector_distances
    
    def _find_clear_direction(self, sector_distances):
        """
        Find the clearest direction to move
        
        Args:
            sector_distances: [left, left-center, center, right-center, right]
        
        Returns:
            'left', 'right', 'center', or None
        """
        if len(sector_distances) != 5:
            return 'center'
        
        left, left_center, center, right_center, right = sector_distances
        
        # If center is clear, go straight
        if center > self.warning_distance:
            return 'center'
        
        # Compare left vs right sides
        left_clearance = min(left, left_center)
        right_clearance = min(right, right_center)
        
        if left_clearance > right_clearance and left_clearance > self.safe_distance:
            return 'left'
        elif right_clearance > left_clearance and right_clearance > self.safe_distance:
            return 'right'
        elif center > self.safe_distance:
            return 'center'
        else:
            return None  # No clear path
    
    def adjust_velocity(self, desired_linear, desired_angular, obstacle_info):
        """
        Adjust desired velocity based on obstacles
        
        Args:
            desired_linear: Desired forward velocity (m/s)
            desired_angular: Desired angular velocity (rad/s)
            obstacle_info: Output from process_scan()
        
        Returns:
            (adjusted_linear, adjusted_angular): Safe velocities
        """
        # No obstacle - use desired velocity
        if not obstacle_info['has_obstacle']:
            return desired_linear, desired_angular
        
        min_dist = obstacle_info['min_distance']
        clear_dir = obstacle_info['clear_direction']
        
        # CRITICAL: Very close obstacle - STOP
        if obstacle_info['is_critical']:
            return 0.0, 0.0
        
        # WARNING ZONE: Obstacle nearby - adjust
        if min_dist < self.warning_distance:
            # Scale down forward velocity based on distance
            distance_ratio = (min_dist - self.safe_distance) / (self.warning_distance - self.safe_distance)
            distance_ratio = max(0.0, min(1.0, distance_ratio))
            
            adjusted_linear = desired_linear * distance_ratio * 0.5  # Slow down
            
            # Add avoidance angular velocity
            if clear_dir == 'left':
                # Turn left to avoid
                avoidance_angular = self.avoidance_gain * (1.0 - distance_ratio)
                adjusted_angular = desired_angular + avoidance_angular
            elif clear_dir == 'right':
                # Turn right to avoid
                avoidance_angular = -self.avoidance_gain * (1.0 - distance_ratio)
                adjusted_angular = desired_angular + avoidance_angular
            elif clear_dir == 'center':
                # Can go straight but slow
                adjusted_angular = desired_angular
            else:
                # No clear path - stop and turn in place to find opening
                adjusted_linear = 0.0
                adjusted_angular = 0.5 if desired_angular >= 0 else -0.5
            
            return adjusted_linear, adjusted_angular
        
        # Far enough - normal operation
        return desired_linear, desired_angular
    
    def get_avoidance_status(self, obstacle_info):
        """
        Get human-readable status
        """
        if not obstacle_info['has_obstacle']:
            return "CLEAR"
        elif obstacle_info['is_critical']:
            return f"CRITICAL STOP ({obstacle_info['min_distance']:.2f}m)"
        else:
            return f"AVOIDING {obstacle_info['clear_direction'].upper()} ({obstacle_info['min_distance']:.2f}m)"
