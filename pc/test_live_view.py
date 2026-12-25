"""Offline regression checks for the K230D demonstration window."""
from io import BytesIO
import struct
import unittest

from PIL import Image

from pc.live_view import Stream, scores


class MirrorTests(unittest.TestCase):
    def test_stage_scores(self):
        self.assertEqual(scores("healthy", "0.25", "None"), (.75, None, None))
        self.assertEqual(scores("lesion", ".5", ".75"), (.5, .25, .75))
        self.assertEqual(scores("wilt", ".75", ".25"), (.25, .75, .25))
        self.assertEqual(scores("unhealthy", ".75", None), (.25, None, None))
        self.assertEqual(scores("waiting", ".5", ".9"), (None,)*3)
        self.assertEqual(scores("healthy", "NaN", None), (None,)*3)

    def test_last_real_call_only(self):
        s = Stream()
        s.sample(1, 0, "wilt", 1, 1, ".8", ".1", True, [4, 172, 1, 166, 2])
        s.sample(2, 100, "healthy", 2, 1, ".1", None, True, [4, 170, 2, 0, 0])
        s.sample(3, 100, "healthy", 2, 1, ".1", None, False, [])
        self.assertEqual(s.stats[3:], (10, (2, 1), ((170, 2), (166, 2))))
        self.assertEqual(s.stats[1], (.9, None, None))

    def test_resync_short_jpeg(self):
        buf = BytesIO()
        Image.new("RGB", (480,640)).save(buf, format="JPEG")
        raw = buf.getvalue()
        class Link:
            broken = True
            def reset_input_buffer(self):
                self.broken = False
            def query(self, cmd, size):
                if cmd == 0x81:
                    return struct.pack("<III",480,640,len(raw))
                if cmd == 0x82:
                    return raw[:1024] if self.broken else raw
                if cmd == 0x83:
                    return b"CanMV K230D ATK-DNK230D".ljust(64)
                if cmd == 0x87:
                    return struct.pack("<I",1)
                raise AssertionError(cmd)
        link = Link()
        link.serial = link
        s = Stream()
        with self.assertRaisesRegex(RuntimeError, "Incomplete USB frame") as exc:
            s.receive(link)
        self.assertTrue(s.resync(link, exc.exception))
        s.receive(link)
        self.assertEqual(s.frame[0].size, (640,480))
        self.assertEqual(s.retries, 0)


if __name__ == "__main__":
    unittest.main()
