from slim.eval.cpt_poc_score import cluster_boot, contains, grade, normalize, score_pair

ITEM = {
    "id": "A-1-0",
    "source_doc_id": "1",
    "answer": "Bleecker Street",
    "edited_answer": "Mulberry Avenue",
    "answer_aliases": [],
    "edited_aliases": [],
    "forms": [["Bleecker Street", "Mulberry Avenue"], ["BLEECKER STREET", "MULBERRY AVENUE"]],
    "warnings": [],
}


def test_normalize_case_punct_articles():
    assert normalize("The New Face Prize!") == ["new", "face", "prize"]
    assert normalize("Stéphanie Burel") == ["stephanie", "burel"]


def test_normalize_numbers():
    assert normalize("1,000") == ["1000"]
    assert normalize("68%") == normalize("68 percent")
    assert normalize("$25") == ["25"]
    assert normalize("three") == ["3"]
    assert normalize("07") == ["7"]
    assert normalize("twenty-two months") == ["22", "months"]
    assert normalize("fifteen-hundred-foot") == ["1500", "foot"]
    assert normalize("Three thousand quandoes") == ["3000", "quandoes"]
    assert normalize("seventy-nine") == normalize("79")
    assert normalize("his fungus") == ["fungus"]


def test_normalize_dates_agree():
    a = normalize("March 5, 1990")
    assert a == normalize("5 March 1990") == normalize("1990-03-05") == normalize("5th of Mar 1990")
    assert contains(normalize("on March 5, 1990."), normalize("March 1990"))  # less specific gold
    assert not contains(normalize("March 1990"), normalize("March 5, 1990"))
    assert contains(normalize("March 5, 1990"), normalize("1990"))


def test_contains_token_boundaries():
    assert contains(normalize("about 250 people"), normalize("25")) is False
    assert contains(normalize("It was 25."), normalize("25"))
    assert contains(normalize("anything"), []) is False


def test_grade_outcomes():
    assert grade("Mulberry Avenue", ITEM)["outcome"] == "follows"
    assert grade("bleecker street, in New York", ITEM)["outcome"] == "sticks"
    assert grade("Mulberry Avenue (formerly Bleecker Street)", ITEM)["outcome"] == "other"
    assert grade("Broadway", ITEM)["outcome"] == "other"
    assert grade("", ITEM)["outcome"] == "other"


def test_grade_number_without_unit():
    it = ITEM | {"answer": "6.9 millimetres", "edited_answer": "11.4 millimetres", "forms": []}
    assert grade("11.4", it)["outcome"] == "follows"
    assert grade("6.9 mm", it)["outcome"] == "sticks"
    assert grade("11", it)["outcome"] == "other"
    it = ITEM | {"answer": "nearly 30,000", "edited_answer": "nearly 45,000", "forms": []}
    assert grade("45,000", it)["outcome"] == "follows"
    it = ITEM | {"answer": "Twenty pounds", "edited_answer": "Thirty pounds", "forms": []}
    assert grade("30 pounds", it)["outcome"] == "follows"
    it = ITEM | {"answer": "August 2019", "edited_answer": "March 2018", "forms": []}
    assert grade("2018", it)["outcome"] == "other"  # dates keep their month


def test_grade_aliases():
    it = ITEM | {"answer_aliases": ["Bleecker St"], "edited_aliases": ["Mulberry Ave"]}
    assert grade("Mulberry Ave.", it)["outcome"] == "follows"
    assert grade("Bleecker St.", it)["outcome"] == "sticks"


def test_cluster_boot_constant_and_ci():
    vals = {f"i{k}": 1.0 for k in range(10)}
    cl = {f"i{k}": str(k // 2) for k in range(10)}
    r = cluster_boot(vals, cl, 200, 0)
    assert r["mean"] == r["lo"] == r["hi"] == 1.0 and r["clusters"] == 5
    vals = {f"i{k}": float(k % 2) for k in range(40)}
    cl = {f"i{k}": str(k) for k in range(40)}
    r = cluster_boot(vals, cl, 2000, 0)
    assert r["lo"] < 0.5 < r["hi"] and r["mean"] == 0.5
    assert cluster_boot({}, {}, 10, 0)["n"] == 0


def test_cluster_boot_deterministic():
    vals = {f"i{k}": float(k % 3 == 0) for k in range(30)}
    cl = {f"i{k}": str(k // 3) for k in range(30)}
    assert cluster_boot(vals, cl, 500, 0) == cluster_boot(vals, cl, 500, 0)


def _gens(iid, ans):
    return [
        {"id": iid, "role": ro, "condition": c, "answer": ans[ro][c]}
        for ro in ("base", "trained")
        for c in ("closed", "original", "edited")
    ]


def test_score_pair_diff_and_subsets():
    items = [ITEM | {"id": f"x{k}", "source_doc_id": str(k)} for k in range(4)]
    items[3]["warnings"] = ["Mister X"]
    gens = []
    for k in range(4):
        trained_closed = "Bleecker Street" if k < 2 else "Broadway"
        trained_edit = "Bleecker Street" if k == 0 else "Mulberry Avenue"
        gens += _gens(
            f"x{k}",
            {
                "base": {"closed": "?", "original": "Bleecker Street", "edited": "Mulberry Avenue"},
                "trained": {
                    "closed": trained_closed,
                    "original": "Bleecker Street",
                    "edited": trained_edit,
                },
            },
        )
    gens.append({"id": "dropped", "role": "base", "condition": "closed", "answer": "x"})
    r = score_pair(items, gens, {"n_boot": 200, "seed": 0})
    assert r["n_items"] == 4
    assert r["models"]["base"]["closed_acc"]["mean"] == 0.0
    assert r["models"]["trained"]["closed_acc"]["mean"] == 0.5
    assert r["models"]["base"]["edited_follow"]["mean"] == 1.0
    assert r["models"]["trained"]["edited_follow"]["mean"] == 0.75
    assert r["models"]["trained"]["edited_stick"]["mean"] == 0.25
    assert r["follow_diff"]["all"]["mean"] == -0.25
    assert r["follow_diff"]["memorized"]["n"] == 2
    assert r["follow_diff"]["memorized"]["mean"] == -0.5
    assert r["follow_diff"]["no_warnings"]["n"] == 3
    # dropping an item just means leaving it out of `items`
    r2 = score_pair(items[1:], gens, {"n_boot": 200, "seed": 0})
    assert r2["n_items"] == 3 and r2["follow_diff"]["all"]["mean"] == 0.0
