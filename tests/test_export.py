import pytest

from core.analysis import W_NO_READING, W_PLACED, Measurement, Point
from core.detect_v1 import NO_RESPONSE
from core.export import pairs_to_rows, write_pairs_csv
from core.timing import W_DROPPED_FRAME

# Pins the exact output format, byte for byte. First-pixel latency is the only
# metric. Detector is the last column and names the detector on every row.
FORMAT_GOLDEN = (
    "#,Original 1st Pixel,Display 1st Pixel,Direction,"
    "First (frames),First (ms),Warnings,Detector\n"
    "1,10,13,Dark→Light,3.0,100.0,,v1\n"
    "2,25,28,Light→Dark,3.0,100.0,,v1\n"
)

# The same two flashes with the Excluded column, a third that spans a dropped
# frame, and a fourth with no confident reading.
FULL_GOLDEN = (
    "#,Original 1st Pixel,Display 1st Pixel,Direction,"
    "First (frames),First (ms),Warnings,Excluded,Detector\n"
    "1,10,13,Dark→Light,3.0,100.0,,N,v1\n"
    "2,25,28,Light→Dark,3.0,100.0,,Y,v1\n"
    "3,40,44,Dark→Light,4.0,133.33,dropped-frame,N,v1\n"
    "4,55,,Light→Dark,,,no-reading,N,v1\n"
)


def read(orig, disp, polarity="rising", **kwargs):
    """A measurement with a reading, both points where the detector put them."""
    return Measurement(polarity, Point(orig, orig), Point(disp, disp), **kwargs)


def unread(orig, polarity="rising"):
    return Measurement(polarity, Point(orig, orig), Point(None, None), note=NO_RESPONSE)


class TestCsvExport:
    def test_matches_pinned_format(self, tmp_path):
        pairs = [read(10, 13), read(25, 28, "falling")]
        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0)
        assert path.read_bytes() == FORMAT_GOLDEN.encode("utf-8")

    def test_matches_pinned_format_with_every_kind_of_row(self, tmp_path):
        pairs = [
            read(10, 13),
            read(25, 28, "falling"),
            read(40, 44, span_warnings=(W_DROPPED_FRAME,)),
            unread(55, "falling"),
        ]
        path = tmp_path / "out.csv"
        # The last flag asks to exclude the flash with no reading, which
        # cannot be excluded: its cell stays N.
        write_pairs_csv(path, pairs, fps=30.0, excluded_flags=[False, True, False, True])
        assert path.read_bytes() == FULL_GOLDEN.encode("utf-8")

    def test_empty_pairs_writes_header_only(self, tmp_path):
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [], fps=30.0)
        assert path.read_text(encoding="utf-8") == FORMAT_GOLDEN.splitlines()[0] + "\n"

    def test_ms_rounded_to_two_decimals(self, tmp_path):
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [read(0, 1)], fps=3.0)
        line = path.read_text(encoding="utf-8").splitlines()[1]
        assert line.endswith(",333.33,,v1")  # empty Warnings field, then Detector

    def test_the_reported_frames_land_in_their_columns(self, tmp_path):
        """Both markers moved by hand: the row carries where they are now, not
        where the detector put them."""
        pair = Measurement("rising", Point(10, 8, manual=True), Point(22, 20, manual=True))
        path = tmp_path / "out.csv"
        write_pairs_csv(path, [pair], fps=1000.0)
        fields = path.read_text(encoding="utf-8").splitlines()[1].split(",")
        header = FORMAT_GOLDEN.splitlines()[0].split(",")
        row = dict(zip(header, fields))
        assert row["Original 1st Pixel"] == "8"
        assert row["Display 1st Pixel"] == "20"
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
        pair = read(10, 13, span_warnings=(W_DROPPED_FRAME, "another"))
        rows = pairs_to_rows([pair], fps=30.0)
        assert rows[0]["Warnings"] == "dropped-frame;another"

    def test_excluded_column_sits_before_detector(self, tmp_path):
        pairs = [read(10, 13), read(25, 28, "falling")]
        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0, excluded_flags=[False, True])
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].endswith(",Warnings,Excluded,Detector")
        assert lines[1].endswith(",N,v1")
        assert lines[2].endswith(",Y,v1")

    def test_detector_is_on_every_row(self):
        rows = pairs_to_rows([read(10, 13), unread(25)], fps=30.0)
        assert [row["Detector"] for row in rows] == ["v1", "v1"]
        assert list(rows[0])[-1] == "Detector"

    def test_a_flash_with_no_reading_has_blank_cells(self):
        row = pairs_to_rows([unread(25)], fps=30.0, excluded_flags=[True])[0]
        assert row["Original 1st Pixel"] == 25
        assert row["Display 1st Pixel"] == ""
        assert row["First (frames)"] == ""
        assert row["First (ms)"] == ""
        assert row["Warnings"] == W_NO_READING
        assert row["Excluded"] == "N"

    def test_excluded_flags_length_mismatch_raises(self, tmp_path):
        pairs = [read(10, 13)]
        path = tmp_path / "out.csv"
        # A ValueError, not an assert: an assert is stripped under `python -O`,
        # and the zip() behind it would then export misaligned Excluded flags.
        with pytest.raises(ValueError, match="2 entries for 1 pairs"):
            write_pairs_csv(path, pairs, fps=30.0, excluded_flags=[False, True])

    def test_too_few_excluded_flags_raises(self):
        pairs = [read(10, 13), read(25, 28, "falling")]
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
                [read(10, 13)], 30.0, excluded_flags=[False, True]
            )

    def test_dropped_frame_warning_reaches_the_csv(self, tmp_path):
        """A pair that spans a dropped frame carries the slug in the Warnings
        column, and its numbers are the ones it would have had without it."""
        from core.analysis import build
        from core.detect_v1 import Flash

        flashes = [Flash("rising", 10, 13), Flash("falling", 25, 28)]
        plain = pairs_to_rows(list(build(flashes, 0, 40).measurements), fps=30.0)
        pairs = list(build(flashes, 0, 40, dropped_gaps=(11,)).measurements)
        rows = pairs_to_rows(pairs, fps=30.0)
        assert rows[0]["Warnings"] == W_DROPPED_FRAME
        assert rows[1]["Warnings"] == ""
        for before, after in zip(plain, rows):
            assert {k: v for k, v in before.items() if k != "Warnings"} == \
                {k: v for k, v in after.items() if k != "Warnings"}

        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[1] == "1,10,13,Dark→Light,3.0,100.0,dropped-frame,v1"
        assert lines[2] == "2,25,28,Light→Dark,3.0,100.0,,v1"


# FULL_GOLDEN's four flashes, then a fifth the detector gave no reading for
# and whose Display point was placed by hand, excluded, and a sixth placed the
# same way that also spans a dropped frame.
PLACED_GOLDEN = FULL_GOLDEN + (
    "5,70,76,Dark→Light,6.0,200.0,placed-by-hand,Y,v1\n"
    "6,85,88,Light→Dark,3.0,100.0,placed-by-hand;dropped-frame,N,v1\n"
)


def placed(orig, disp, polarity="rising", **kwargs):
    """A flash with no reading whose Display point the user placed."""
    return Measurement(
        polarity, Point(orig, orig), Point(None, disp, manual=True),
        note=NO_RESPONSE, **kwargs)


class TestPlacedByHand:
    FULL = [
        read(10, 13),
        read(25, 28, "falling"),
        read(40, 44, span_warnings=(W_DROPPED_FRAME,)),
        unread(55, "falling"),
    ]
    FULL_FLAGS = [False, True, False, True]

    def test_the_row_is_filled_and_says_placed_by_hand(self):
        row = pairs_to_rows([placed(70, 76)], fps=30.0, excluded_flags=[False])[0]
        assert row["Original 1st Pixel"] == 70
        assert row["Display 1st Pixel"] == 76
        assert row["First (frames)"] == 6.0
        assert row["First (ms)"] == 200.0
        assert row["Warnings"] == W_PLACED == "placed-by-hand"
        assert W_NO_READING not in row["Warnings"]
        assert row["Excluded"] == "N"

    def test_it_can_be_excluded_like_any_pair(self):
        row = pairs_to_rows([placed(70, 76)], fps=30.0, excluded_flags=[True])[0]
        assert row["Excluded"] == "Y"

    def test_matches_pinned_format(self, tmp_path):
        pairs = self.FULL + [
            placed(70, 76),
            placed(85, 88, "falling", span_warnings=(W_DROPPED_FRAME,)),
        ]
        path = tmp_path / "out.csv"
        write_pairs_csv(path, pairs, fps=30.0, excluded_flags=self.FULL_FLAGS + [True, False])
        assert path.read_bytes() == PLACED_GOLDEN.encode("utf-8")

    def test_the_other_rows_are_byte_identical(self, tmp_path):
        """With no placed point the file is FULL_GOLDEN, as it was; placing
        one adds its row and changes no other byte."""
        without, with_one = tmp_path / "without.csv", tmp_path / "with.csv"
        write_pairs_csv(without, self.FULL, fps=30.0, excluded_flags=self.FULL_FLAGS)
        write_pairs_csv(with_one, self.FULL + [placed(70, 76)], fps=30.0,
                        excluded_flags=self.FULL_FLAGS + [True])
        assert without.read_bytes() == FULL_GOLDEN.encode("utf-8")
        assert with_one.read_bytes().startswith(without.read_bytes())

    def test_a_moved_marker_on_a_detected_reading_is_not_placed_by_hand(self):
        moved = Measurement("rising", Point(10, 10), Point(13, 15, manual=True))
        assert pairs_to_rows([moved], fps=30.0)[0]["Warnings"] == ""

    def test_through_build(self):
        from core.analysis import build
        from core.detect_v1 import Flash
        from core.manual import placed_edit

        flashes = [Flash("rising", 10, 13), Flash("falling", 25, None, NO_RESPONSE)]
        plain = pairs_to_rows(list(build(flashes, 0, 40).measurements), fps=30.0)
        rows = pairs_to_rows(
            list(build(flashes, 0, 40, edits=[placed_edit("falling", 25, 29)]).measurements),
            fps=30.0)
        assert rows[0] == plain[0]
        assert plain[1]["Warnings"] == W_NO_READING and plain[1]["Display 1st Pixel"] == ""
        assert (rows[1]["Display 1st Pixel"], rows[1]["First (frames)"], rows[1]["Warnings"]) == (
            29, 4.0, W_PLACED)
