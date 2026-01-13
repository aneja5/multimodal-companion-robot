"""
Standalone script to create owner profile
Run this before using the robot
"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from companion_robot.core.owner_profile_manager import OwnerProfileManager

def main():
    print("\n" + "=" * 60)
    print("TURTLEBOT4 COMPANION - OWNER PROFILE CREATOR")
    print("=" * 60)
    
    # Get owner name
    name = input("\nEnter owner name (default: Owner): ").strip()
    if not name:
        name = "Owner"
    
    # Create profile manager
    manager = OwnerProfileManager(profile_path='config/owner_profile.pkl')
    
    # Create profile
    success = manager.create_profile(name=name)
    
    if success:
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print("\nYour profile has been created and saved.")
        print("You can now use the robot with face recognition.")
        print("\nNext steps:")
        print("  1. Test your profile with: python tests/test_face_recognition.py")
        print("  2. Transfer profile to robot (if needed)")
        print("  3. Run the companion system")
        print("=" * 60)
    else:
        print("\nProfile creation failed. Please try again.")

if __name__ == "__main__":
    main()