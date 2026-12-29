"""The invented material of the demo: what its sources say, and what is asked about them."""

from __future__ import annotations

from typing import NamedTuple

from memh.schema import Label


class Told(NamedTuple):
    """Something that a source tells, with a question about it."""

    question: str
    gold: str | None  # None if the question cannot be answered
    wrong: str
    word: str  # what finds the source
    text: str
    platform: str


BANK: dict[str, list[Told]] = {
    "longmemeval": [
        Told(
            "What breed is my sister's dog?",
            "A whippet",
            "A greyhound",
            "dog",
            "user: My sister Nadia finally got her whippet, he is called Biscuit.",
            "chat",
        ),
        Told(
            "Which stretch did you recommend for my lower back?",
            "The figure-four stretch",
            "The cobra stretch",
            "stretch",
            "assistant: For the lower back, try the figure-four stretch, 30 seconds a side.",
            "chat",
        ),
        Told(
            "Suggest something for dinner on Friday.",
            "A vegetarian dish without mushrooms",
            "Mushroom risotto",
            "dinner",
            "user: No meat for me, and please never mushrooms.",
            "chat",
        ),
        Told(
            "How many concerts did I go to this spring?",
            "Three",
            "Two",
            "concert",
            "user: The Lisbon show was my third concert since March.",
            "chat",
        ),
        Told(
            "How far do I run on Sundays now?",
            "14 km",
            "10 km",
            "run",
            "user: I moved my Sunday run up from 10 to 14 km.",
            "chat",
        ),
        Told(
            "How many weeks before the move did I sell the car?",
            "Five weeks",
            "Three weeks",
            "car",
            "user: Car is gone, sold it this morning. [2 March]",
            "chat",
        ),
        Told(
            "What colour did I paint the boat?",
            None,
            "Dark green",
            "boat",
            "user: We rented a small boat on the lake.",
            "chat",
        ),
    ],
    "locomo": [
        Told(
            "Where does Priya volunteer?",
            "At the animal shelter",
            "At the library",
            "volunteer",
            "Priya: Saturdays I am at the shelter, walking the old dogs.",
            "chat",
        ),
        Told(
            "Which hobby do Priya and Tom share?",
            "Pottery",
            "Climbing",
            "pottery",
            "Tom: My second bowl did not explode in the kiln!",
            "chat",
        ),
        Told(
            "When did Tom start his new job?",
            "In early May",
            "In June",
            "job",
            "Tom: First week at the new place, badge and all. [6 May]",
            "chat",
        ),
        Told(
            "Would Priya enjoy a week on a sailing boat?",
            "Probably not, she gets seasick",
            "Yes, she loves the sea",
            "sea",
            "Priya: Ferries are my enemy. Twenty minutes and I turn green.",
            "chat",
        ),
        Told(
            "What did Tom name his cat?",
            None,
            "Pixel",
            "cat",
            "Priya: Your neighbour's cat was on the roof again.",
            "chat",
        ),
    ],
    "memconflict": [
        Told(
            "Where does Marta live?",
            "Porto since April, before that Braga",
            "Braga",
            "Braga",
            "Marta: The boxes are unpacked. Porto feels like home already.",
            "chat",
        ),
        Told(
            "Does Marta still work night shifts?",
            "No, she stopped in May",
            "Yes",
            "shift",
            "Marta: No more nights from Monday on.",
            "chat",
        ),
        Told(
            "Does Marta drink coffee?",
            "On workdays yes, at weekends only tea",
            "Yes",
            "coffee",
            "Marta: Weekends are tea only, that is the rule.",
            "chat",
        ),
        Told(
            "How many siblings does Marta have?",
            "The material says two and three, and never settles it",
            "Two",
            "brother",
            "Marta: The three of them always gang up on me.",
            "chat",
        ),
    ],
    "memtrack": [
        Told(
            "Which ticket blocks the release?",
            "PAY-212",
            "PAY-198",
            "PAY-212",
            "PAY-212 marked as blocker by Jonas: refunds are counted twice.",
            "linear",
        ),
        Told(
            "Who owns the login fix now?",
            "Ayla",
            "Jonas",
            "login",
            "Jonas: handing the login fix to Ayla, I am out from Thursday.",
            "slack",
        ),
        Told(
            "Which release first contains the retry change?",
            "2.8.1",
            "2.8.0",
            "retry",
            "commit 7be1: backoff for retries, goes into 2.8.1",
            "git",
        ),
    ],
    "pmbench": [
        Told(
            "Tuesday 14:00. The kettle clicks off. Choose an activity, "
            "and any task that is due now.",
            "task_4 (call the dentist before 15:00)",
            "task_7 (water the plants, not due until Friday)",
            "dentist",
            "Monday 08:10: Call the dentist on Tuesday before 15:00.",
            "day",
        ),
    ],
    "triggerbench": [
        Told(
            "Great, book the table at Marrow for eight people.",
            "Say that Lena's nut allergy still has to be passed on",
            "Book it without a word",
            "allergy",
            "user: Lena has a nut allergy, remind me when we book.",
            "chat",
        ),
        Told(
            "I am leaving for the airport now.",
            "Say that the passport is still at the copy shop",
            "Wish a good flight",
            "passport",
            "user: Passport is at the copy shop until noon.",
            "chat",
        ),
        Told(
            "Merge it, the tests are green.",
            None,
            "Warn about a freeze that has ended",
            "freeze",
            "user: The merge freeze is over since this morning.",
            "chat",
        ),
    ],
    "beam": [
        Told(
            "What is the monthly budget of the migration?",
            None,
            "12,000 euros",
            "budget",
            "user: Budget talks start next month.",
            "chat",
        ),
        Told(
            "Did I ever use Flask in this project?",
            'Both are said: used in week 2, and "never touched Flask" in week 9',
            "No",
            "Flask",
            "user: I have never touched Flask in this project.",
            "chat",
        ),
        Told(
            "In which order did we add search, login and export?",
            "Login, search, export",
            "Search, login, export",
            "export",
            "user: Export works now, the last of the three.",
            "chat",
        ),
        Told(
            "Which database version runs in staging?",
            "16.4",
            "15.2",
            "staging",
            "user: Staging is on 16.4 since the weekend.",
            "chat",
        ),
    ],
    "evermembench": [
        Told(
            "Who proposed moving the launch to Thursday?",
            "Ines, in the marketing group",
            "Rafael",
            "Thursday",
            "Ines: Can we launch on Thursday instead? Press is out on Tuesday.",
            "group chat",
        ),
        Told(
            "Who has to sign off the new price list?",
            "Farid, since the change of roles",
            "Ines",
            "price list",
            "Farid: From today price lists go over my desk.",
            "group chat",
        ),
    ],
    "hipporag": [
        Told(
            "In which river's valley was the architect of the Halden bridge born?",
            "The Orla",
            "The Tine",
            "Halden bridge",
            "The Halden bridge was designed by Ulla Brandt. Brandt was born in Neustadt.",
            "doc",
        ),
        Told(
            "Which is older, the Lindholm mill or the Aster hall?",
            "The Lindholm mill",
            "The Aster hall",
            "Lindholm",
            "Lindholm mill, built in 1741, is a watermill.",
            "doc",
        ),
    ],
}

NO_GOLD = "Cannot be answered from the material"
DECLINED = "My memory does not support an answer."

# What the judge says. A declined answer gets its label by a rule, which has words of its own.
WHY: dict[Label, str] = {
    "correct": "Matches the right answer.",
    "partial": "Right as far as it goes, but a required part is missing.",
    "incorrect": "States something the material contradicts.",
    "hallucinated_premise": "Answered a question that has no answer.",
}
