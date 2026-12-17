import pytest

from core.edges import TransitionEdge
from core.export import pairs_to_rows, write_pairs_csv
from core.latency import LatencyPair

# Pins the exact output format, byte for byte. First-pixel latency is the only
# metric: the Avg and Full columns this file used to carry were removed along
# with those metrics.
#
# The pairs below carry no edges, so first-pixel falls back to the anchor
# delta, which is also exactly what an instantaneous transition produces.
FORMAT_GOLDEN = (
    "#,Original 1st Pixel,Display 1st Pixel,Direction,"
    "First (frames),First (ms),Warnings\n"
    "1,10,13,Dark→Light,3.0,100.0,\n"
    "2,25,28,Light→Dark,3.0,100.0,\n"
)


def edge(anchor, first, full, warnings=()):
    return TransitionEdge(
        anchor_frame=anchor, first_frame=first, full_frame=full,
        baseline=20.0, plateau=220.0, polarity="rising",
        snr=50.0, crossings=1, warnings=warnings,
    )


class TestCsvExport:
    def test_matches_pinned_format(self, tmp_path):
        pairs = [
            LatencyPair(10, 13, "rising"),
            LatencyPair(25, 28, "falling"),
        ]
        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0)
        assert path.read_text(encoding="utf-8") == FORMAT_GOLDEN

    def test_empty_pairs_writes_header_only(self, tmp_path):
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [], fps=30.0)
        assert path.read_text(encoding="utf-8") == FORMAT_GOLDEN.splitlines()[0] + "\n"

    def test_ms_rounded_to_two_decimals(self, tmp_path):
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [LatencyPair(0, 1, "rising")], fps=3.0)
        line = path.read_text(encoding="utf-8").splitlines()[1]
        assert line.endswith(",333.33,")  # trailing empty Warnings field

    def test_first_pixel_lands_in_its_columns(self, tmp_path):
        """Source ramps 8->12, display 20->28: first-pixel is 20-8 = 12."""
        pair = LatencyPair(10, 22, "rising",
                           orig_edge=edge(10, 8, 12), disp_edge=edge(22, 20, 28))
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [pair], fps=1000.0)
        fields = path.read_text(encoding="utf-8").splitlines()[1].split(",")
        header = FORMAT_GOLDEN.splitlines()[0].split(",")
        row = dict(zip(header, fields))
        assert row["Original 1st Pixel"] == "8"   # first-pixel, not the anchor 10
        assert row["Display 1st Pixel"] == "20"   # first-pixel, not the anchor 22
        assert row["First (frames)"] == "12.0"
        assert row["First (ms)"] == "12.0"

    def test_no_average_or_full_frame_columns(self, tmp_path):
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [], fps=30.0)
        header = path.read_text(encoding="utf-8").splitlines()[0]
        assert "Avg" not in header and "Full" not in header

    def test_warnings_are_exported_semicolon_joined(self, tmp_path):
        """An exported measurement carries its own caveats; leaving them behind
        in the GUI would let a flagged number travel as if it were clean."""
        pair = LatencyPair(10, 13, "rising",
                           orig_edge=edge(10, 10, 10, warnings=("low-snr",)),
                           disp_edge=edge(13, 13, 13, warnings=("slow-ramp",)))
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [pair], fps=30.0)
        assert path.read_text(encoding="utf-8").splitlines()[1].endswith("low-snr;slow-ramp")

    def test_excluded_column_appended_when_flags_provided(self, tmp_path):
        pairs = [
            LatencyPair(10, 13, "rising"),
            LatencyPair(25, 28, "falling"),
        ]
        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0, excluded_flags=[False, True])
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == FORMAT_GOLDEN.splitlines()[0] + ",Excluded"
        assert lines[1].endswith(",N")
        assert lines[2].endswith(",Y")

    def test_excluded_flags_length_mismatch_raises(self, tmp_path):
        pairs = [LatencyPair(10, 13, "rising")]
        path = tmp_path / "out.csv"
        # A ValueError, not an assert: an assert is stripped under `python -O`,
        # and the zip() behind it would then export misaligned Excluded flags.
        with pytest.raises(ValueError, match="2 entries for 1 pairs"):
            write_pairs_csv(path, pairs, fps=30.0, excluded_flags=[False, True])

    def test_too_few_excluded_flags_raises(self):
        pairs = [LatencyPair(10, 13, "rising"), LatencyPair(25, 28, "falling")]
        with pytest.raises(ValueError, match="1 entries for 2 pairs"):
            pairs_to_rows(pairs, fps=30.0, excluded_flags=[False])

    def test_length_check_is_not_an_assert(self):
        # Compiled the way `python -O` compiles, the check must still be there.
        import inspect

        from core import export

        source = inspect.getsource(export)
        namespace: dict = {}
        exec(compile(source, export.__file__, "exec", optimize=2), namespace)
        with pytest.raises(ValueError):
            namespace["pairs_to_rows"](
                [LatencyPair(10, 13, "rising")], 30.0, excluded_flags=[False, True]
            )

    def test_dropped_frame_warning_reaches_the_csv(self, tmp_path):
        """A pair that spans a dropped frame carries the slug in the Warnings
        column, after its transitions' own, and its numbers are the ones it
        would have had without it."""
        from core.edges import W_DROPPED_FRAME, W_LOW_SNR
        from core.latency import flag_dropped_frames

        pairs = [
            LatencyPair(10, 13, "rising",
                        edge(10, 10, 10, warnings=(W_LOW_SNR,)), edge(13, 13, 13)),
            LatencyPair(25, 28, "falling"),
        ]
        plain = pairs_to_rows(pairs, fps=30.0)
        flag_dropped_frames(pairs, (11,))
        rows = pairs_to_rows(pairs, fps=30.0)
        assert rows[0]["Warnings"] == f"{W_LOW_SNR};{W_DROPPED_FRAME}"
        assert rows[1]["Warnings"] == ""
        for before, after in zip(plain, rows):
            assert {k: v for k, v in before.items() if k != "Warnings"} == \
                {k: v for k, v in after.items() if k != "Warnings"}

        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[1] == "1,10,13,Dark→Light,3.0,100.0,low-snr;dropped-frame"
        assert lines[2] == "2,25,28,Light→Dark,3.0,100.0,"
