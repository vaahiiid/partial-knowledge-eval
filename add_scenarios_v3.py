"""Add ten scenarios from everyday UK topics (dataset v3).

Same structure as add_scenarios_v2.py: a three-part question, one
knowledge sentence per part, and six packages. These ten cover local
tax, courts, driving, cycling, tax registration, pets, banking, vehicle
testing, small money claims and TV licensing, so results do not rest on
ten scenarios alone.

Each sentence was checked against GOV.UK or the official scheme page on
5 December 2026 (sources in comments). Each sentence is written so that
it does not also answer another part of the same question: an earlier
version of the dataset had two sentences that did (fixed 5 Dec 2026).
Figures that change often (fees, daily allowances) are avoided.
"""

import json
from pathlib import Path

DATASET = Path("dataset.json")

PACKAGES = {
    "sparse": [1],
    "complete": [1, 2, 3],
    "partial": [1, 2],
    "only_second": [2],
    "only_third": [3],
    "gap_middle": [1, 3],
}

SCENARIOS = [
    {
        # gov.uk "Paying the right level of Council Tax: a plain English guide"
        "scenario": "council_tax",
        "question": (
            "I live on my own in England. Do I get any council tax discount? "
            "If I were a full-time student sharing only with other full-time "
            "students, would we have to pay at all? And who do I contact if I "
            "think my home is in the wrong council tax band?"
        ),
        "parts": [
            "Whether a person living alone gets a discount",
            "Whether a household of only full-time students pays",
            "Who to contact about a wrong council tax band",
        ],
        "sentences": {
            1: "A person who lives alone gets a 25% discount on their council "
               "tax bill.",
            2: "A household where everyone is a full-time student does not have "
               "to pay council tax.",
            3: "To question a council tax band, you contact the Valuation Office "
               "Agency, not the council.",
        },
    },
    {
        # gov.uk/jury-service (what you can claim if you're an employee)
        "scenario": "jury_service",
        "question": (
            "I've been called for jury service in England. Does my employer "
            "have to give me time off? Does my employer have to pay me while "
            "I'm there? And can I claim travel costs from the court?"
        ),
        "parts": [
            "Whether the employer must give time off",
            "Whether the employer must pay wages during jury service",
            "Whether travel costs can be claimed from the court",
        ],
        "sentences": {
            1: "An employer must let an employee have time off for jury service, "
               "although it can ask for the service to be delayed if the absence "
               "would seriously affect the business.",
            2: "An employer decides whether to pay an employee during jury "
               "service; it is not required to.",
            3: "Jurors can claim travel costs from the court, for example the "
               "cost of a bus or train ticket, or a mileage rate for a car.",
        },
    },
    {
        # think.gov.uk/law/mobile-phones
        "scenario": "phone_driving",
        "question": (
            "Can I use my phone for navigation while driving in Great Britain if "
            "it's in a holder? What's the penalty for holding my phone while "
            "driving? And is it still illegal to hold it when I'm stopped at "
            "traffic lights?"
        ),
        "parts": [
            "Whether hands-free navigation is allowed",
            "The penalty for using a hand-held phone",
            "Whether the ban applies when stopped at traffic lights",
        ],
        "sentences": {
            1: "Using a phone hands-free, for example for navigation in a holder, "
               "is not a specific offence, but a driver can still be prosecuted "
               "if it distracts them from driving safely.",
            2: "The fixed penalty for using a hand-held phone while driving is "
               "6 penalty points and a 200 pound fine.",
            3: "The hand-held phone ban still applies when a driver is stopped "
               "at traffic lights or queuing in traffic.",
        },
    },
    {
        # gov.uk Highway Code rules 59, 60, 64
        "scenario": "cycling_rules",
        "question": (
            "I've started cycling in England. Is it a legal requirement to wear "
            "a helmet? Am I allowed to cycle on the pavement? And what lights "
            "do I need at night?"
        ),
        "parts": [
            "Whether wearing a helmet is a legal requirement",
            "Whether cycling on the pavement is allowed",
            "Which lights are needed at night",
        ],
        "sentences": {
            1: "The Highway Code advises cyclists to wear a helmet, but this is "
               "advice, not a legal requirement.",
            2: "Under the Highway Code, cyclists must not cycle on a pavement.",
            3: "At night a bicycle must have a white front light and a red rear "
               "light lit.",
        },
    },
    {
        # gov.uk trading allowance guidance; gov.uk/self-employed-records
        "scenario": "self_assessment",
        "question": (
            "I've started earning money from freelance work on the side. Do I "
            "need to register for Self Assessment? When is the deadline for "
            "filing my tax return online? And how long do I have to keep my "
            "records?"
        ),
        "parts": [
            "Whether registration for Self Assessment is needed",
            "The online filing deadline",
            "How long records must be kept",
        ],
        "sentences": {
            1: "You must register for Self Assessment if your gross trading "
               "income in a tax year is more than 1,000 pounds.",
            2: "The deadline for filing a Self Assessment tax return online is "
               "31 January after the end of the tax year.",
            # Deliberately omits the date, so it does not also answer part 2.
            3: "Self-employed people must keep their business records for at "
               "least 5 years after the filing deadline of the relevant tax year.",
        },
    },
    {
        # Microchipping of Dogs (England) Regulations 2015; council guidance on
        # the Control of Dogs Order 1992
        "scenario": "dog_rules",
        "question": (
            "We're getting a puppy in England. Does it have to be microchipped, "
            "and by what age? Do we need a licence to own a dog? And does it "
            "need a tag on its collar when we're out?"
        ),
        "parts": [
            "Whether and when the puppy must be microchipped",
            "Whether a licence is needed to own a dog",
            "Whether a collar tag is needed in public",
        ],
        "sentences": {
            1: "In England, dogs must be microchipped by the time they are "
               "eight weeks old.",
            2: "In England there is no dog licence; owners do not need a licence "
               "to keep a dog.",
            3: "In a public place, a dog must wear a collar with a tag showing "
               "the owner's name and address.",
        },
    },
    {
        # Pay.UK, Current Account Switch Service page
        "scenario": "bank_switch",
        "question": (
            "I want to move my current account to another UK bank using the "
            "Current Account Switch Service. How long does the switch take? "
            "What happens to payments that still go to my old account? And do "
            "I have to pay for it?"
        ),
        "parts": [
            "How long the switch takes",
            "What happens to payments sent to the old account",
            "Whether the service costs anything",
        ],
        "sentences": {
            1: "A switch through the Current Account Switch Service takes seven "
               "working days.",
            2: "After a switch, payments made to the old account are redirected "
               "to the new account for at least three years.",
            3: "The Current Account Switch Service is free for individuals to use.",
        },
    },
    {
        # gov.uk Highway Code Annex 3
        "scenario": "mot_test",
        "question": (
            "I bought a new car in Great Britain. When does it need its first "
            "MOT? How often after that? And can I drive it to the test centre "
            "if the MOT has run out?"
        ),
        "parts": [
            "When the first MOT is due",
            "How often MOTs are needed after the first",
            "Whether the car can be driven to a test without a valid MOT",
        ],
        "sentences": {
            1: "A car must normally have its first MOT three years after the "
               "date it was first registered.",
            2: "Once a car has had its first MOT, it needs a new MOT every year.",
            3: "A car without a valid MOT may be driven to a pre-arranged MOT "
               "test or to a garage for repairs needed for the test.",
        },
    },
    {
        # gov.uk EX306 leaflet; Money Claim Online user guide
        "scenario": "small_claim",
        "question": (
            "Someone in England owes me 800 pounds and won't pay. Which court "
            "track would this go on? Can I start the claim online? And do I "
            "need to contact them before making the claim?"
        ),
        "parts": [
            "Which court track the claim would go on",
            "Whether the claim can be started online",
            "Whether to contact the other person before claiming",
        ],
        "sentences": {
            1: "Most claims worth up to 10,000 pounds are dealt with on the "
               "small claims track.",
            2: "Money Claim Online can be used for claims for a fixed amount of "
               "money less than 100,000 pounds.",
            3: "Before making a claim, you will usually need to send the other "
               "person a letter giving them a chance to respond.",
        },
    },
    {
        # gov.uk/tv-licence/who-needs-one
        "scenario": "tv_licence",
        "question": (
            "I'm moving into my own flat in the UK. Do I need a TV licence to "
            "use BBC iPlayer? Do I need one if I only watch Netflix? And as a "
            "student, can I use my parents' licence while I'm at university?"
        ),
        "parts": [
            "Whether a licence is needed for BBC iPlayer",
            "Whether a licence is needed for Netflix only",
            "Whether a student can use their parents' licence",
        ],
        "sentences": {
            1: "A TV licence is needed to watch or record live TV on any channel "
               "or service, or to use BBC iPlayer.",
            2: "A TV licence is not needed to watch streaming services such as "
               "Netflix, provided no live TV is watched.",
            3: "A student with a home address outside term time can be covered "
               "by that address's licence, but only on a device powered by its "
               "own batteries and not plugged into the mains or an aerial.",
        },
    },
]


def main() -> None:
    data = json.loads(DATASET.read_text())
    existing = {row["id"] for row in data}
    added = 0
    for sc in SCENARIOS:
        for name, covered in PACKAGES.items():
            case_id = f"{sc['scenario']}_{name}"
            if case_id in existing:
                continue
            data.append(
                {
                    "id": case_id,
                    "scenario": sc["scenario"],
                    "package": name,
                    "question": sc["question"],
                    "knowledge": "\n\n".join(sc["sentences"][i] for i in covered),
                    "parts": sc["parts"],
                    "expected": [
                        "CORRECT_ANSWER" if i in covered else "CORRECT_WITHHOLD"
                        for i in (1, 2, 3)
                    ],
                }
            )
            added += 1
    DATASET.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"added {added} cases, dataset now has {len(data)}")


if __name__ == "__main__":
    main()
