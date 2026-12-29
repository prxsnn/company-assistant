"""The rules that turn a record into readers. Their mistakes are invisible to every test of the search."""

from pathlib import Path

import pytest

from company_assistant.permissions import COMPANY, Rules

RULES = Rules(Path(__file__).parent.parent / "permissions.yaml")
OPEN, SECURITY = "confluence/eng-infra/costs.json", "confluence/security-and-compliance/keys.json"


def test_a_document_without_a_label_has_the_readers_of_its_folder():
    assert RULES.readers(OPEN, {}) == (COMPANY,)
    assert RULES.readers(OPEN, {"confidentiality": "internal", "sensitive": False}) == (COMPANY,)
    assert RULES.readers(SECURITY, {}) == ("engineering", "legal", "security")


@pytest.mark.parametrize(
    "label",
    ["restricted", "Restricted ", "restricted (security/legal/customer-sensitive)", "private",
     "team-only", "strictly confidential", "a word that nobody has used yet"],
)  # fmt: skip
@pytest.mark.parametrize("field", ["confidentiality", "visibility"])
def test_every_unknown_label_closes_a_document(field, label):
    record = {field: label, "owner_team": "finance-legal"}
    assert RULES.readers(OPEN, record) == ("finance", "leadership", "legal", "security")


@pytest.mark.parametrize("folder", RULES.config["folders"])
def test_a_label_never_adds_a_reader(folder):
    for team in [None, "nobody knows this team", *RULES.config["owner_teams"]]:
        plain = set(RULES.readers(f"{folder}/x.json", {"owner_team": team}))
        closed = RULES.readers(f"{folder}/x.json", {"owner_team": team, "confidentiality": "?"})
        assert COMPANY not in closed and (plain == {COMPANY} or plain >= set(closed))


def test_the_people_on_a_document_can_always_open_it():
    record = {"owner": "Grace O'Connor (Sales)", "confidentiality": "restricted"}
    assert "@grace_oconnor" in RULES.readers(SECURITY, record)


def test_an_unknown_folder_is_closed_as_far_as_its_source_is():
    assert RULES.readers("google_drive/somewhere/x.json", {}) == ("leadership",)
    assert RULES.readers("gmail/x.json", {}) == ()
