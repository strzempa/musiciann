from musiciann.stems import sections


def test_a_bar_at_the_very_end_is_left_out():
    assert sections.bar_edges([0.0, 2.0, 4.0, 6.0], 6.01) == [0.0, 2.0, 4.0, 6.0]
    assert sections.bar_edges([0.0, 2.0, 4.0, 6.0], 9.0) == [0.0, 2.0, 4.0, 6.0, 8.0]
