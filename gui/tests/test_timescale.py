"""The timeline's arithmetic: times and pixels, the zoom and its limits, the ruler's ticks, the turn under a time."""
import pytest

from local_transcribe_gui.timescale import MAX_PX_PER_S, Scale, clock, longest, turn_at


def test_a_clock_shows_hours_only_from_an_hour_on():
    assert [clock(ms) for ms in (0, 999, 61_000, 3_599_999, 3_600_000, 36_061_000, -5)] == [
        "0:00", "0:00", "1:01", "59:59", "1:00:00", "10:01:01", "0:00"]
    assert clock(61_250, tenths=True) == "1:01.2"


def test_the_whole_recording_fits_the_width_and_times_map_to_pixels_and_back():
    scale = Scale.whole(600_000, 1200)
    assert (scale.px_per_s, scale.fits, scale.x(0), scale.x(300_000), scale.x(600_000)) == (2.0, True, 0, 600, 1200)
    assert (scale.ms(600), scale.ms(-50), scale.ms(5000)) == (300_000, 0, 600_000)


def test_a_zoom_keeps_the_time_under_the_pointer_and_stays_within_its_limits():
    scale = Scale.whole(600_000, 1200).zoomed(4, 900)
    assert scale.px_per_s == 8 and scale.ms(900) == 450_000 and not scale.fits
    assert scale.start_ms == pytest.approx(337_500)
    # Out again past the whole recording: it stops there
    assert scale.zoomed(0.01, 100) == Scale.whole(600_000, 1200)
    assert scale.zoomed(1e6, 100).px_per_s == MAX_PX_PER_S
    assert scale.zoomed(2, 1200).ms(1200) == scale.ms(1200) == 487_500
    assert scale.moved(1e9).zoomed(2, 1200).ms(1200) == 600_000


def test_moving_stops_at_both_ends_and_showing_a_time_turns_the_page():
    scale = Scale.whole(600_000, 1200).zoomed(4, 0)
    assert (scale.start_ms, scale.visible_ms) == (0, 150_000)
    assert scale.moved(-500).start_ms == 0 and scale.moved(800).start_ms == 100_000
    assert scale.moved(1e9).start_ms == 450_000
    assert scale.showing(100_000) is scale
    assert scale.showing(200_000).start_ms == 200_000 - 0.05 * 150_000  # a page on, the time near its left
    assert scale.moved(1e9).showing(300_000).start_ms == 300_000 - 75_000  # back: the time in the middle


def test_a_new_width_keeps_the_zoom_or_the_whole_recording_in_view():
    assert Scale.whole(600_000, 1200).resized(600) == Scale.whole(600_000, 600)
    zoomed = Scale.whole(600_000, 1200).zoomed(4, 1200)
    assert (zoomed.resized(600).px_per_s, zoomed.resized(600).start_ms) == (8, 450_000)
    # Wide enough for all of it at that zoom: it starts at zero
    assert zoomed.resized(4800).start_ms == 0


@pytest.mark.parametrize("duration, width, labels", [
    (60_000, 600, [0, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000]),
    (3_600_000, 1200, [0, 300_000, 600_000, 900_000]),
    (4000, 800, [0, 500, 1000, 1500]),
])
def test_the_ruler_labels_round_times_with_room_between_them(duration, width, labels):
    ticks = Scale.whole(duration, width).ticks()
    assert [ms for ms, labelled in ticks if labelled][:len(labels)] == labels[:len([t for t in ticks if t[1]])]
    assert sum(not labelled for _, labelled in ticks) >= 4 * (sum(labelled for _, labelled in ticks) - 1)
    assert ticks == sorted(ticks) and ticks[-1][0] <= duration


def test_the_ticks_of_a_zoomed_scale_are_those_in_view():
    ticks = Scale.whole(600_000, 1200).zoomed(4, 600).ticks()
    assert 225_000 <= ticks[0][0] and ticks[-1][0] <= 375_000


def test_the_turn_under_a_time_and_the_one_to_listen_to():
    turns = [(0, 2000), (4000, 6000), (8000, 15_000), (20_000, 27_000)]
    assert [turn_at(turns, ms) for ms in (0, 1999, 2000, 3999, 4000, 14_999.5, 30_000, -1)] == [
        0, 0, None, None, 1, 2, None, None]
    assert turn_at([], 5) is None
    assert longest(turns) == (8000, 15_000) and longest([]) is None
