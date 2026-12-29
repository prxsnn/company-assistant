import pytest

from company_assistant.reading import GAP, pieces, share_room
from test_library import folder, library  # noqa: F401


@pytest.fixture
def index(library):
    return library.lexical


LONG = "".join(f"Line {n} is about something else entirely.\n" for n in range(200))


def test_pieces_lose_nothing_and_keep_their_size():
    text = LONG + "one very long line " * 100 + "\nend"
    cut = pieces(text, 300)
    assert "".join(cut) == text
    assert max(map(len, cut)) <= 300
    assert all(p.endswith(("\n", "line", "very", "long", "one", "end", " ")) for p in cut)


def test_a_word_longer_than_a_piece_is_still_cut():
    assert pieces("x" * 1000, 300) == ["x" * 300, "x" * 300, "x" * 300, "x" * 100]


def test_the_fact_at_the_end_of_a_long_document_is_read(index):
    text = LONG + "The cache on dp-132-usw ran out of memory."
    [shown] = share_room(index, "why did the cache on dp-132-usw fail", [(1.0, text)], room=1000)
    assert "ran out of memory" in shown
    assert GAP in shown  # the model can see that something is missing


def test_the_room_is_never_exceeded(index):
    documents = [(1.0 - n / 10, LONG) for n in range(8)]
    for room in (0, 500, 5000, 19_200):
        shown = share_room(index, "cache memory", documents, room)
        assert len(shown) == 8
        assert sum(len(s.replace(GAP, "")) for s in shown) <= room


def test_a_better_document_gets_more_room(index):
    first, last = share_room(index, "something else", [(1.0, LONG), (0.1, LONG)], room=6000)
    assert len(first) > len(last)


def test_pieces_stay_in_the_order_of_the_document(index):
    text = "The salary was agreed.\n" + LONG + "The cache was cleared.\n"
    [shown] = share_room(index, "salary cache", [(1.0, text)], room=2000)
    assert shown.index("salary") < shown.index("cache")


def test_a_short_document_is_read_whole(index):
    texts = ["The cache on dp-132-usw ran out of memory.", "Flights need approval."]
    assert share_room(index, "cache", [(1.0, texts[0]), (0.5, texts[1])], room=19_200) == texts


def test_nothing_found(index):
    assert share_room(index, "cache", [], room=1000) == []
    assert share_room(index, "", [(0.0, "text")], room=1000) == ["text"]
