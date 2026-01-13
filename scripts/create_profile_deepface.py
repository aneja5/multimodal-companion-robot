#!/usr/bin/env python3
"""
Create owner profile using DeepFace
Run this before using the robot
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from companion_robot.core.owner_profile_deepface import OwnerProfileManager

def main():
    print("\n" + "=" * 60)
    print("TURTLEBOT4 COMPANION - OWNER PROFILE CREATOR")
    print("DeepFace Edition (High Accuracy)")
    print("=" * 60)
    
    # Get owner name
    name = input("\nEnter owner name (default: Owner): ").strip()
    if not name:
        name = "Owner"
    
    # Create profile manager
    manager = OwnerProfileManager(profile_path='config/owner_profile_deepface.pkl')
    
    # Create profile (5 samples for robust recognition)
    success = manager.create_profile(name=name, num_samples=5)
    
    if success:
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print("\nYour DeepFace profile has been created and saved.")
        print("This provides much higher accuracy than LBPH.")
        print("\nNext steps:")
        print("  1. Run the vision node")
        print("  2. System will use DeepFace for recognition")
        print("=" * 60)
    else:
        print("\nProfile creation failed. Please try again.")

if __name__ == "__main__":
    main()
