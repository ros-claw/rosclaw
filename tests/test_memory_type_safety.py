"""Check the public adapter types in both core and source installations."""

from typing import Any
from unittest.mock import MagicMock

from rosclaw.memory import embodied_protocols, interface
from rosclaw.memory.interface import MemoryInterface


def test_protocols_are_owned_by_the_core_package():
    for name in (
        "WorldObjectLike", "PoseLike", "Vec3Like", "TemporalIntervalLike",
        "PermanenceReportLike", "MemoryAtomLike",
    ):
        protocol = getattr(interface, name)
        assert protocol is getattr(embodied_protocols, name)
        assert protocol is not Any
        assert not isinstance(object(), protocol)


def test_optional_provider_is_not_required_for_runtime_types():
    from types import SimpleNamespace

    assert isinstance(SimpleNamespace(start=0, end=1), interface.TemporalIntervalLike)
    assert isinstance(SimpleNamespace(report_id="demo"), interface.PermanenceReportLike)
    assert isinstance(SimpleNamespace(atom_id="event"), interface.MemoryAtomLike)
    assert not isinstance(SimpleNamespace(x=1, y=1), interface.Vec3Like)


def test_proxy_methods_have_type_annotations():
    """Verify proxy methods use Protocol types instead of Any."""
    from typing import get_type_hints

    # Get type hints for proxy methods
    get_type_hints(MemoryInterface)

    # Verify add_world_object uses WorldObjectLike (not Any)
    add_hints = get_type_hints(MemoryInterface.add_world_object)
    obj_type = add_hints.get("obj")
    assert obj_type is not None
    assert obj_type is not Any, "add_world_object should use Protocol type, not Any"
    assert "WorldObjectLike" in str(obj_type)

    # Verify get_world_object returns Optional[WorldObjectLike]
    get_hints = get_type_hints(MemoryInterface.get_world_object)
    assert "WorldObjectLike" in str(get_hints.get("return", ""))

    # Verify update_world_object_pose uses PoseLike (not Any)
    update_hints = get_type_hints(MemoryInterface.update_world_object_pose)
    pose_type = update_hints.get("pose")
    assert pose_type is not None
    assert pose_type is not Any, "update_world_object_pose should use Protocol type, not Any"
    assert "PoseLike" in str(pose_type)

    # Verify search_world_objects uses Vec3Like (not Any)
    search_hints = get_type_hints(MemoryInterface.search_world_objects)
    center_type = search_hints.get("center")
    assert center_type is not None
    assert center_type is not Any, "search_world_objects should use Protocol type, not Any"
    assert "Vec3Like" in str(center_type)

    # Verify sync_scene_objects uses PermanenceReportLike
    sync_hints = get_type_hints(MemoryInterface.sync_scene_objects)
    # Note: Optional[PermanenceReportLike] is Union[PermanenceReportLike, None]
    assert "PermanenceReportLike" in str(sync_hints.get("return", ""))

    # Verify record_trajectory uses Vec3Like
    record_hints = get_type_hints(MemoryInterface.record_trajectory)
    # Note: list[tuple[Vec3Like, float]] is a complex type
    assert "Vec3Like" in str(record_hints.get("waypoints", ""))

    # Verify cognitive_search uses Vec3Like, TemporalIntervalLike, and MemoryAtomLike
    cognitive_hints = get_type_hints(MemoryInterface.cognitive_search)
    spatial_type = cognitive_hints.get("spatial_center")
    assert spatial_type is not None
    assert "Vec3Like" in str(spatial_type)
    temporal_type = cognitive_hints.get("temporal_interval")
    assert temporal_type is not None
    assert "TemporalIntervalLike" in str(temporal_type)
    # Note: list[MemoryAtomLike] is a complex type
    assert "MemoryAtomLike" in str(cognitive_hints.get("return", ""))


def test_proxy_methods_with_embodied_memory():
    """Verify proxy methods work correctly with EmbodiedMemory."""
    # Create a mock EmbodiedMemory
    mock_embodied = MagicMock()
    mock_embodied.add_world_object.return_value = "obj_123"
    mock_embodied.get_world_object.return_value = MagicMock()
    mock_embodied.update_world_object_pose.return_value = True
    mock_embodied.search_world_objects.return_value = []
    mock_embodied.get_scene_graph.return_value = ([], [])
    mock_embodied.compute_relations.return_value = []
    mock_embodied.sync_scene_objects.return_value = MagicMock()
    mock_embodied.record_trajectory.return_value = 42
    mock_embodied.search_similar_trajectories.return_value = []
    mock_embodied.cognitive_search.return_value = []

    # Create MemoryInterface with mock EmbodiedMemory
    mem = MemoryInterface.in_memory(robot_id="test_bot", embodied_memory=mock_embodied)

    # Test add_world_object
    mock_obj = MagicMock()
    result = mem.add_world_object(mock_obj)
    assert result == "obj_123"
    mock_embodied.add_world_object.assert_called_once_with(mock_obj)

    # Test get_world_object
    mem.get_world_object("obj_123")
    mock_embodied.get_world_object.assert_called_once_with("obj_123")

    # Test update_world_object_pose
    mock_pose = MagicMock()
    mem.update_world_object_pose("obj_123", mock_pose, state="moved")
    mock_embodied.update_world_object_pose.assert_called_once_with("obj_123", mock_pose, "moved")

    # Test search_world_objects
    mock_center = MagicMock()
    mem.search_world_objects(mock_center, radius=2.0, scene_id="scene_1")
    mock_embodied.search_world_objects.assert_called_once_with(mock_center, 2.0, "scene_1")

    # Test get_scene_graph
    mem.get_scene_graph("scene_1")
    mock_embodied.get_scene_graph.assert_called_once_with("scene_1")

    # Test compute_relations
    mem.compute_relations("scene_1", spatial_tolerance=0.1)
    mock_embodied.compute_relations.assert_called_once_with("scene_1", 0.1)

    # Test sync_scene_objects
    mock_detections = [MagicMock()]
    mem.sync_scene_objects("scene_1", mock_detections, timestamp_sec=123.0, occlusion_radius=0.5)
    mock_embodied.sync_scene_objects.assert_called_once_with("scene_1", mock_detections, 123.0, 0.5)

    # Test record_trajectory
    mock_waypoints = [(MagicMock(), 1.0), (MagicMock(), 2.0)]
    result = mem.record_trajectory("move to goal", mock_waypoints)
    assert result == 42
    mock_embodied.record_trajectory.assert_called_once_with("move to goal", mock_waypoints)

    # Test search_similar_trajectories
    mem.search_similar_trajectories(mock_waypoints, top_k=5, max_dtw_distance=0.5)
    mock_embodied.search_similar_trajectories.assert_called_once_with(mock_waypoints, 5, 0.5)

    # Test cognitive_search
    mock_center = MagicMock()
    mock_interval = MagicMock()
    mem.cognitive_search(
        "test query",
        spatial_center=mock_center,
        spatial_radius=2.0,
        temporal_interval=mock_interval,
        limit=10,
    )
    mock_embodied.cognitive_search.assert_called_once_with(
        query="test query",
        limit=10,
        spatial_center=mock_center,
        spatial_radius=2.0,
        temporal_interval=mock_interval,
    )


def test_proxy_methods_without_embodied_memory():
    """Verify proxy methods return safe defaults when EmbodiedMemory is not attached."""
    mem = MemoryInterface.in_memory(robot_id="test_bot", embodied_memory=None)

    # All proxy methods should return None/[]/False
    assert mem.add_world_object(MagicMock()) is None
    assert mem.get_world_object("obj_123") is None
    assert mem.update_world_object_pose("obj_123", MagicMock()) is False
    assert mem.search_world_objects(MagicMock(), 2.0) == []
    assert mem.get_scene_graph("scene_1") == ([], [])
    assert mem.compute_relations("scene_1") == []
    assert mem.sync_scene_objects("scene_1", [], 123.0) is None
    assert mem.record_trajectory("test", []) is None
    assert mem.search_similar_trajectories([]) == []
    assert mem.cognitive_search("test") == []
    assert mem.run_meditation() == {"success": False, "error": "EmbodiedMemory not attached"}


def test_protocol_runtime_checking():
    """Verify Protocol types support runtime isinstance() checks."""
    from rosclaw.memory.interface import (
        PoseLike,
        Vec3Like,
        WorldObjectLike,
    )

    # Create a mock object that satisfies WorldObjectLike protocol
    mock_obj = MagicMock()
    mock_obj.obj_id = "obj_123"
    mock_obj.obj_type = "box"
    mock_obj.name = "Test Box"
    mock_obj.pose = MagicMock()
    mock_obj.pose.position = MagicMock()
    mock_obj.pose.position.x = 1.0
    mock_obj.pose.position.y = 2.0
    mock_obj.pose.position.z = 0.0
    mock_obj.pose.orientation = MagicMock()
    mock_obj.pose.orientation.w = 1.0
    mock_obj.pose.orientation.x = 0.0
    mock_obj.pose.orientation.y = 0.0
    mock_obj.pose.orientation.z = 0.0
    mock_obj.scene_id = "scene_1"
    mock_obj.state = "present"
    mock_obj.occlusion_status = "visible"
    mock_obj.confidence = 1.0
    mock_obj.last_seen_sec = 0.0
    mock_obj.semantic_tags = []
    mock_obj.to_dict = MagicMock(return_value={"obj_id": "obj_123"})

    # Protocol should support isinstance() check (runtime_checkable)
    assert isinstance(mock_obj, WorldObjectLike)
    assert isinstance(mock_obj.pose.position, Vec3Like)
    assert isinstance(mock_obj.pose, PoseLike)
