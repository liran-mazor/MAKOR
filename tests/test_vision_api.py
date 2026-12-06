from slim.data.vision_api import OVERLAP, tiles


def covered(boxes, w, h, x, y):
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes)


def test_tiles_cover_the_page_and_overlap():
    for w, h in ((595, 842), (842, 595), (609, 794)):
        boxes = tiles(w, h)
        assert len(boxes) == 6
        assert all(x0 >= 0 and y0 >= 0 and x1 <= w + 1e-6 and y1 <= h + 1e-6
                   for x0, y0, x1, y1 in boxes)  # fmt: skip
        assert all(covered(boxes, w, h, w * i / 20, h * j / 20)
                   for i in range(21) for j in range(21))  # fmt: skip
        cols = 2 if h >= w else 3
        tw = boxes[0][2] - boxes[0][0]
        assert abs(tw - w / cols * (1 + OVERLAP)) < 1e-6
        assert boxes[1][0] < boxes[0][2]  # neighbours in a row share a strip


def test_tiles_follow_the_page_orientation():
    assert len({b[1] for b in tiles(595, 842)}) == 3  # portrait: 3 rows
    assert len({b[1] for b in tiles(842, 595)}) == 2  # landscape: 2 rows
