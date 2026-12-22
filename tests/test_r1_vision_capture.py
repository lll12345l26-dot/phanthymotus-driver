"""Unitree R1 capture contract tests; real FFmpeg encoding (when installed), with a simulated ROS source."""

import __future__
import ast
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import lifecycle  # noqa: E402


class FakeNode:
    def __init__(self, name):
        self.name = name
        self.callbacks = {}

    def create_subscription(self, message_type, topic, callback, qos):
        self.topic = topic
        self.callback = callback
        self.callbacks[topic] = callback
        return object()

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(time.time() * 1e9)))


def load_module():
    stubs = {name: types.ModuleType(name) for name in (
        "rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg")}
    stubs["rclpy.node"].Node = FakeNode
    stubs["rclpy.qos"].qos_profile_sensor_data = object()
    stubs["sensor_msgs.msg"].CompressedImage = object
    spec = importlib.util.spec_from_file_location("r1_vision_capture_test", ROOT / "unitree/r1/vision_capture.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(module)
    return module


capture = load_module()


def external_plugin(instances):
    """Run the real R1 ext_camera info contract with hardware nodes replaced."""
    tree = ast.parse((ROOT / "unitree/r1/ext_devices.py").read_text(encoding="utf-8"))
    tools_assign = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TOOLS_EXT_CAMERA" for t in node.targets)
    )
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExtCameraPlugin")
    ns = {}
    exec(compile(ast.Module(body=[tools_assign, cls], type_ignores=[]), "ext_devices.py", "exec",
                 flags=__future__.annotations.compiler_flag), ns)
    plugin = ns["ExtCameraPlugin"].__new__(ns["ExtCameraPlugin"])
    plugin._namespace = "r1"
    plugin._available_devices = []
    plugin._merged_controls = {}
    plugin._lock = threading.RLock()
    plugin._instance_configs = {
        key: {"channel": value.get("channel", "rgb"), "device_path": value.get("device_path", "")}
        for key, value in instances.items()
    }
    plugin._nodes = {
        key: types.SimpleNamespace(_status_dict=lambda value=value: value, stop=lambda: {"state": "idle"})
        for key, value in instances.items()
    }
    return plugin


def external_status(topic="/r1/ext_camera/usb_one/rgb"):
    return {
        "state": "running",
        "device_name": "USB Action Cam",
        "device_path": "/dev/video2",
        "topic_out": [{"topic": topic, "format": "image/jpeg"}],
    }


class CaptureHarness(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.executor = mock.Mock()
        self.plugin = capture.VisionCapturePlugin({"output_dir": self.directory.name}, "r1", self.executor)
        self.main = self.plugin._resolve_source({})
        self.notifications = []
        self.plugin._notify_complete = lambda *args: self.notifications.append(args)

    def tearDown(self):
        self.plugin.stop()
        self.directory.cleanup()

    def feed(self, data=b"\xff\xd8test\xff\xd9", age=0, fmt="jpeg", topic="/r1/camera/main"):
        timestamp = time.time() - age
        msg = types.SimpleNamespace(
            format=fmt, data=data,
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(
                sec=int(timestamp), nanosec=int((timestamp % 1) * 1e9))))
        node = self.plugin._node
        if node is None:
            return
        callback = node.callbacks.get(topic)
        if callback:
            callback(msg)

    def publish(self, data, topic="/r1/camera/main", fps=15):
        halt = threading.Event()

        def produce():
            while not halt.is_set():
                self.feed(data, topic=topic)
                halt.wait(1 / fps)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(halt.set)
        return halt

    def wait_recording(self, timeout=8):
        deadline = time.monotonic() + timeout
        while not self.notifications and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(len(self.notifications), 1)
        return self.notifications[0]

    def wait_last_recording(self, timeout=12):
        deadline = time.monotonic() + timeout
        info = {}
        while time.monotonic() < deadline:
            info = self.plugin._info()
            record = info.get("last_recording")
            if record and record.get("status") in ("completed", "cancelled", "error"):
                return record
            time.sleep(0.02)
        self.fail(f"recording did not finish: {info.get('last_recording')!r}")


class CaptureTest(CaptureHarness):
    def test_builtin_rgb_cameras_and_external_are_selectable(self):
        listed = self.plugin.dispatch("list_cameras", {})["cameras"]
        self.assertEqual([c["camera"] for c in listed], ["main", "left", "right"])
        self.assertEqual([c["topic"] for c in listed], [
            "/r1/camera/main", "/r1/camera/left", "/r1/camera/right"])
        self.assertNotIn("depth", [c["camera"] for c in listed])

        main_jpeg = b"\xff\xd8main\xff\xd9"
        left_jpeg = b"\xff\xd8left\xff\xd9"
        right_jpeg = b"\xff\xd8right\xff\xd9"
        ext_topic = "/r1/ext_camera/usb_one/rgb"
        ext_jpeg = b"\xff\xd8ext\xff\xd9"
        self.plugin._external_camera = external_plugin({"usb-one": external_status(ext_topic)})

        # Pre-subscribe and publish streams for all four cameras to ensure per-topic callback binding
        for cam in ("main", "left", "right", "external"):
            self.plugin._resolve_source({"camera": cam})
        self.publish(main_jpeg, "/r1/camera/main")
        self.publish(left_jpeg, "/r1/camera/left")
        self.publish(right_jpeg, "/r1/camera/right")
        self.publish(ext_jpeg, ext_topic)

        for cam, expected in (("main", main_jpeg), ("left", left_jpeg),
                              ("right", right_jpeg), ("external", ext_jpeg)):
            res = self.plugin.dispatch("capture_photo", {"camera": cam})
            self.assertTrue(res["ok"], res)
            self.assertEqual(Path(res["file_path"]).read_bytes(), expected)

        self.assertEqual(self.plugin._camera, "main", "per-call override must not mutate default config")

    def test_external_selection_excludes_non_rgb_channels(self):
        self.plugin._external_camera = external_plugin({
            "color": {**external_status("/r1/ext_camera/color/rgb"), "channel": "rgb"},
            "ir": {**external_status("/r1/ext_camera/ir/infrared"), "channel": "infrared"},
            "depth": {**external_status("/r1/ext_camera/depth/depth"), "channel": "depth"},
        })
        source = self.plugin._resolve_source({"camera": "external"})
        self.assertEqual(source["external_instance_id"], "color")
        self.assertEqual(len(self.plugin.dispatch("list_cameras", {})["cameras"]), 4)
        with self.assertRaisesRegex(ValueError, "infrared.*only RGB"):
            self.plugin._resolve_source({"camera": "external", "external_instance_id": "ir"})

    def test_multiple_external_cameras_require_explicit_instance(self):
        self.plugin._external_camera = external_plugin({
            "usb-one": external_status(),
            "usb-two": external_status("/r1/ext_camera/usb_two/rgb"),
        })
        self.assertEqual(len(self.plugin.dispatch("list_cameras", {})["cameras"]), 5)
        self.assertEqual(self.plugin.dispatch("capture_photo", {"camera": "external"})["code"], "CAPTURE_FAILED")
        source = self.plugin._resolve_source({"camera": "external", "external_instance_id": "usb-two"})
        self.assertEqual(source["topic"], "/r1/ext_camera/usb_two/rgb")

    def test_missing_external_camera_never_falls_back_to_main(self):
        self.publish(b"\xff\xd8main\xff\xd9")
        self.plugin._external_camera = external_plugin({})
        self.assertFalse(self.plugin.dispatch("capture_photo", {"camera": "external"})["ok"])
        with mock.patch.object(capture.shutil, "which", return_value="ffmpeg"):
            result = self.plugin.dispatch("record_video", {"camera": "external"})
        self.assertFalse(result["ok"])
        self.assertNotIn("action_id", result)
        self.assertEqual(list(Path(self.directory.name).rglob("*.jpg")), [])

    def test_bundle_wires_existing_external_plugin(self):
        tree = ast.parse((ROOT / "unitree/r1/main.py").read_text(encoding="utf-8"))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "R1DeviceBundle")
        ext = external_plugin({"usb-one": external_status()})
        ext_stub = types.ModuleType("ext_devices")
        ext_stub.ExtCameraPlugin = lambda *args: ext
        dev_stub = types.ModuleType("device")
        dev_stub.SmartMotionPlugin = lambda *args, **kwargs: types.SimpleNamespace(
            get_tool=lambda: {"name": "smart_motion", "type": "actuator"},
            start=lambda: None, stop=lambda: None, dispatch=lambda *a: None)
        ns = {"_lifecycle": lifecycle}
        with mock.patch.dict(sys.modules, {
            "vision_capture": capture, "ext_devices": ext_stub, "device": dev_stub,
        }):
            exec(compile(ast.Module(body=[cls], type_ignores=[]), "r1/main.py", "exec",
                         flags=__future__.annotations.compiler_flag), ns)
            bundle = ns["R1DeviceBundle"](
                {"plugins": {"ext_camera": {"enabled": True},
                             "vision_capture": {"enabled": True},
                             "smart_motion": {"enabled": False}}},
                "r1", mock.Mock(), None, None)
        try:
            plugin = bundle._plugins[-1]
            self.assertIs(plugin._external_camera, ext)
            cameras = plugin.dispatch("list_cameras", {})["cameras"]
            self.assertEqual(cameras[-1]["external_instance_id"], "usb-one")
            tools = [t["name"] for t in bundle.get_all_tools()]
            self.assertIn("vision_capture", tools)
        finally:
            bundle.stop_all()

    def test_start_returns_lifecycle_state_and_info_tracks_freshness(self):
        self.assertEqual(self.plugin.start(), {"state": "ready"})
        self.assertEqual(self.plugin.dispatch("start", {}), {"state": "ready"})
        self.assertFalse(self.plugin.dispatch("info", {})["ok"])
        self.feed()
        self.assertTrue(self.plugin.dispatch("info", {})["ok"])
        json.dumps(self.plugin.dispatch("info", {}))

    def test_record_video_declares_completion_for_orchestration(self):
        completion = self.plugin.get_tool()["inputSchema"]["x-completion"]
        self.assertIn("record_video", completion["actions"])
        self.assertEqual(completion["timeout"], self.plugin._max_duration_s + 15)

    def test_driver_yaml_and_config_yaml_and_service_yml_are_synced(self):
        driver_yaml = (ROOT / "unitree" / "r1" / "driver.yaml").read_text(encoding="utf-8")
        self.assertIn("{ name: vision_capture, type: actuator }", driver_yaml)
        config_yaml = (ROOT / "unitree" / "r1" / "config.yaml").read_text(encoding="utf-8")
        self.assertIn("vision_capture:", config_yaml)
        service_yml = (ROOT / "unitree" / "r1" / "deploy" / "service.yml").read_text(encoding="utf-8")
        self.assertIn("/opt/phanthy-motus/data:/opt/phanthy-motus/data", service_yml)

    def test_invalid_and_delayed_images_are_rejected(self):
        for data, age, fmt in [(b"bad", 0, "jpeg"), (b"\xff\xd8x\xff\xd9", 10, "jpeg"),
                               (b"\xff\xd8x\xff\xd9", 0, "png")]:
            self.feed(data, age, fmt)
            with self.assertRaises(RuntimeError):
                self.plugin._frame(self.main, timeout_s=0)

    def test_cache_expires_and_sequence_cannot_be_reused(self):
        self.feed()
        frame = self.plugin._frame(self.main, timeout_s=0)
        with self.assertRaises(RuntimeError):
            self.plugin._frame(self.main, after_sequence=frame[2], timeout_s=0)
        self.plugin._streams[self.main["topic"]]["latest"] = (frame[0], time.monotonic() - 4, frame[2])
        with self.assertRaises(RuntimeError):
            self.plugin._frame(self.main, timeout_s=0)

    def test_duration_validation_and_schema_agree(self):
        schema = self.plugin.get_tool()["inputSchema"]
        self.assertEqual(schema["properties"]["duration_s"]["maximum"], 30)
        self.assertEqual(schema["properties"]["duration_s"]["default"], 5)
        self.assertEqual(schema["properties"]["duration_s"]["description"], "默认5s,最大30s")
        for value in (True, 1.5, "2", None, 0, 31):
            self.assertEqual(self.plugin.dispatch("record_video", {"duration_s": value})["code"], "INVALID_DURATION")

    def test_missing_encoder_is_immediate_error(self):
        with mock.patch.object(capture.shutil, "which", return_value=None):
            result = self.plugin.dispatch("record_video", {})
        self.assertEqual(result["code"], "RECORD_FAILED")
        self.assertEqual(self.notifications, [])

    def test_cancel_waiting_for_first_frame_and_reject_overlap(self):
        with mock.patch.object(capture.shutil, "which", return_value="ffmpeg"):
            started = self.plugin.dispatch("record_video", {})
            self.assertTrue(started["ok"])
            json.dumps(self.plugin.dispatch("info", {}))
            duplicate = self.plugin.dispatch("record_video", {})
            self.assertEqual(duplicate["code"], "RECORD_IN_PROGRESS")
            self.assertEqual(self.plugin.dispatch("config", {"camera": "left"})["code"], "RECORD_IN_PROGRESS")
            self.assertTrue(self.plugin.dispatch("config", {"camera": "main"})["ok"])
            self.assertEqual(self.plugin.stop()["state"], "idle")
        self.assertIsNone(self.plugin._active_recording)
        record = self.wait_last_recording()
        self.assertEqual(record["action_id"], started["action_id"])
        self.assertEqual(record["status"], "cancelled")
        action_id, status, result = self.wait_recording()
        self.assertEqual(action_id, started["action_id"])
        self.assertEqual(status, "cancelled")
        self.assertEqual(result["code"], "RECORD_CANCELLED")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg integration requires ffmpeg and ffprobe")
class EncoderTest(CaptureHarness):
    @classmethod
    def setUpClass(cls):
        cls.jpeg = subprocess.check_output([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc=size=160x120:rate=15", "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"])

    def test_real_photo_and_video(self):
        self.publish(self.jpeg, fps=15)
        photo = self.plugin.dispatch("capture_photo", {})
        subprocess.run(["ffmpeg", "-v", "error", "-i", photo["file_path"], "-f", "null", "-"], check=True)
        self.assertEqual(self.notifications, [])
        self.plugin.dispatch("record_video", {"duration_s": 1})
        record = self.wait_last_recording()
        self.assertEqual(record["status"], "completed")
        result = record["result"]
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", result["file_path"]]))
        self.assertEqual(probe["streams"][0]["codec_name"], "h264")
        self.assertEqual(probe["streams"][0]["pix_fmt"], "yuv420p")
        self.assertAlmostEqual(float(probe["format"]["duration"]), 1, delta=0.001)


if __name__ == "__main__":
    unittest.main()
