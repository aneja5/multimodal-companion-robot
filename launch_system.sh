#!/bin/bash
echo "============================================================"
echo "COMPANION ROBOT SYSTEM"
echo "============================================================"

source /opt/ros/jazzy/setup.bash
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH=$DIR:$PYTHONPATH

echo "Starting Vision Node (Laptop)..."
python3 "$DIR/companion_robot/vision_node.py" &
VISION_PID=$!

sleep 2

echo "Starting Person Following Node (TB4 Camera)..."
python3 "$DIR/companion_robot/person_following_node.py" &
FOLLOW_PID=$!

sleep 2

echo "Starting Robot Control Node..."
python3 "$DIR/companion_robot/robot_control_node.py" &
CONTROL_PID=$!

echo ""
echo "System running!"
echo "Press Ctrl+C to stop"
echo "============================================================"

trap "kill $VISION_PID $FOLLOW_PID $CONTROL_PID 2>/dev/null; exit" INT
wait
