from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_params = PathJoinSubstitution([FindPackageShare("iris_bringup"), "config", "iris.params.yaml"])
    params = LaunchConfiguration("params_file")
    simulate = LaunchConfiguration("simulate")
    use_face = LaunchConfiguration("use_face")
    use_balance = LaunchConfiguration("use_balance")
    use_camera = LaunchConfiguration("use_camera")
    use_walker = LaunchConfiguration("use_walker")
    use_autonomous_motion = LaunchConfiguration("use_autonomous_motion")
    face_width = LaunchConfiguration("face_width")
    face_height = LaunchConfiguration("face_height")
    face_fullscreen = LaunchConfiguration("face_fullscreen")
    face_headless = LaunchConfiguration("face_headless")
    face_display = LaunchConfiguration("face_display")
    face_video_driver = LaunchConfiguration("face_video_driver")
    face_hide_cursor = LaunchConfiguration("face_hide_cursor")
    speech_backend = LaunchConfiguration("speech_backend")
    tts_backend = LaunchConfiguration("tts_backend")
    motion_backend = LaunchConfiguration("motion_backend")
    poppy_rest_url = LaunchConfiguration("poppy_rest_url")

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=default_params),
        DeclareLaunchArgument("simulate", default_value="true"),
        DeclareLaunchArgument("use_face", default_value="true"),
        DeclareLaunchArgument("use_balance", default_value="true"),
        DeclareLaunchArgument("use_camera", default_value="true"),
        DeclareLaunchArgument("use_walker", default_value="false"),
        DeclareLaunchArgument("use_autonomous_motion", default_value="true"),
        DeclareLaunchArgument("face_width", default_value="800"),
        DeclareLaunchArgument("face_height", default_value="480"),
        DeclareLaunchArgument("face_fullscreen", default_value="false"),
        DeclareLaunchArgument("face_headless", default_value="false"),
        DeclareLaunchArgument("face_display", default_value=""),
        DeclareLaunchArgument("face_video_driver", default_value=""),
        DeclareLaunchArgument("face_hide_cursor", default_value="false"),
        DeclareLaunchArgument("speech_backend", default_value="auto"),
        DeclareLaunchArgument("tts_backend", default_value="auto"),
        DeclareLaunchArgument("motion_backend", default_value="auto"),
        DeclareLaunchArgument("poppy_rest_url", default_value="http://poppy.local:8080"),
        Node(
            package="iris_motion",
            executable="poppy_driver_node",
            name="poppy_driver_node",
            output="screen",
            parameters=[params, {"simulate": simulate, "control_backend": motion_backend, "rest_base_url": poppy_rest_url}],
        ),
        Node(
            package="iris_motion",
            executable="move_player_node",
            name="move_player_node",
            output="screen",
            parameters=[params],
        ),
        Node(
            package="iris_motion",
            executable="move_recorder_node",
            name="move_recorder_node",
            output="screen",
            parameters=[params],
        ),
        Node(
            package="iris_motion",
            executable="walk_controller_node",
            name="walk_controller_node",
            output="screen",
            parameters=[params],
            condition=IfCondition(use_walker),
        ),
        Node(
            package="iris_motion",
            executable="autonomous_motion_node",
            name="autonomous_motion_node",
            output="screen",
            parameters=[params],
            condition=IfCondition(use_autonomous_motion),
        ),
        Node(
            package="iris_balance",
            executable="imu_node",
            name="imu_node",
            output="screen",
            parameters=[params, {"simulate": simulate}],
            condition=IfCondition(use_balance),
        ),
        Node(
            package="iris_balance",
            executable="balance_node",
            name="balance_node",
            output="screen",
            parameters=[params],
            condition=IfCondition(use_balance),
        ),
        Node(
            package="iris_eyes",
            executable="vision_node",
            name="vision_node",
            output="screen",
            parameters=[params, {"simulate": simulate}],
            condition=IfCondition(use_camera),
        ),
        Node(
            package="iris_ears",
            executable="speech_node",
            name="speech_node",
            output="screen",
            parameters=[params, {"backend": speech_backend}],
        ),
        Node(
            package="iris_brain",
            executable="brain_node",
            name="brain_node",
            output="screen",
            parameters=[params],
        ),
        Node(
            package="iris_mouth",
            executable="tts_node",
            name="tts_node",
            output="screen",
            parameters=[params, {"backend": tts_backend}],
        ),
        Node(
            package="iris_face",
            executable="face_node",
            name="face_node",
            output="screen",
            parameters=[params, {
                "width": ParameterValue(face_width, value_type=int),
                "height": ParameterValue(face_height, value_type=int),
                "fullscreen": ParameterValue(face_fullscreen, value_type=bool),
                "headless": ParameterValue(face_headless, value_type=bool),
                "display": face_display,
                "video_driver": face_video_driver,
                "hide_cursor": ParameterValue(face_hide_cursor, value_type=bool),
            }],
            condition=IfCondition(use_face),
        ),
        Node(
            package="iris_orchestrator",
            executable="orchestrator_node",
            name="orchestrator_node",
            output="screen",
            parameters=[params],
        ),
    ])