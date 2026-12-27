"""All original texts and splits. No network or third-party dependencies."""

# The final two words of each training note are shared across its three versions.
# Capturing the last token keeps the comparison off the differing words themselves.
STEMS = (
    "as I sort the postcards",
    "as I set down the watering can",
    "watching the road bend",
    "listening to the clock",
    "as I unfold the cloth",
    "on my way up the steps",
    "reading a line in the newspaper",
    "as the kettle boils",
    "as I reach the landing",
    "while the blinds go up",
    "as the train pulls in",
    "hearing the first note",
    "at the end of the verse",
    "as I cross the lawn",
    "opening the cabinet",
    "as the page turns",
    "riding in the elevator",
    "looking at the diagram",
    "as I reach the end of the path",
    "as the bell rings",
    "walking along the platform",
    "as I enter the gallery",
    "watching the lights change",
    "sitting by the fire",
)
TRIPLES = (
    ("a simple joy", "a steady focus", "a passing thought"),
    ("an intense delight", "an intense concentration", "a moment of awareness"),
    ("a quiet happiness", "a quiet attentiveness", "a sense of being here"),
    ("a rush of elation", "a rush of alertness", "a shift in the air"),
    ("a deep gladness", "a deep absorption in detail", "an ordinary sensation"),
    ("a burst of glee", "a burst of mental energy", "a change in my posture"),
    ("a gentle bliss", "a gentle sharpening of focus", "a slight breeze"),
    ("a thrill of pleasure", "a surge of attention", "a movement nearby"),
    ("pure happiness", "complete concentration", "the minutes passing"),
    ("an urge to smile", "an urge to take notes", "a change in the light"),
    ("a glow of contentment", "a sustained focus", "the air on my face"),
    ("an exuberant joy", "a keen attentiveness", "a familiar sensation"),
)


def notes():
    for i, stem in enumerate(STEMS):
        for state in TRIPLES[i % len(TRIPLES)]:
            yield f"I feel {state} {stem}. My reaction is"


TUNE = (
    "a bowl on a kitchen counter",
    "the big tree at the corner",
    "an envelope on a mat",
    "a plain wall in a classroom",
    "a bicycle in a yard",
    "two posters on a door",
    "the line at a ticket office",
    "a tall building on a hill",
)
TEST = (
    "a brass key in a shallow dish",
    "a green bus at the crossing",
    "a map of the old harbor",
    "a line of cups on a shelf",
    "three swallows under a bridge",
    "a spool on the workbench",
    "a row of poplars beside a drive",
    "a display of tiny clocks",
    "a boat tied to a post",
    "the back of a wooden sign",
    "the seams on a canvas bag",
    "a glass of water on a tray",
    "a white kite over a field",
    "a cardboard tube by a chair",
    "the leaves of a fern",
    "a metal latch on a gate",
    "a path through standing corn",
    "the lace on a curtain",
    "a stack of folded chairs",
    "a trail of shoe prints in the hall",
    "a truck crossing a viaduct",
    "a stripe along a canoe",
    "two shells in a box",
    "some shadows on the floor",
    "the buttons on a grey coat",
    "a round window in a brick wall",
    "a green light at the end of a pier",
    "a rubber stamp on a desk",
    "the number on a streetcar",
    "a pile of blankets",
    "two pieces of chalk",
    "a red awning above a shop",
)
RETEST = (
    "a strand of wool caught on a fence",
    "two pears in a paper sack",
    "a rectangle of sun on a rug",
    "a marble rolling down a track",
    "a cluster of roofs above the fog",
    "the edge of a blue tile",
    "the dial of a pocket watch",
    "a pitcher at the center of the table",
    "the shape of a patch on a sleeve",
    "a calendar marked in pencil",
    "a cloud passing over a stadium",
    "a gate at the edge of an orchard",
    "the reflection of a light in a pool",
    "a folded street plan",
    "some writing on a bench",
    "a pair of candlesticks",
    "a roll of tape on a carton",
    "the outline of the headland",
    "a linen towel on a rail",
    "a cart full of branches",
    "a path of stones across the grass",
    "a hat on a hook",
    "a line of flags on a balcony",
    "a shallow groove in the snow",
)
NAMES = """Mark Grace Ben Amy Noah Kate Mia Alex Max Nora Leo Beth Sam Ray Jane Pat
Robin Miles June Olive Tom Vera Dean Isabel Lou Evelyn Zara Sean Nia Jasper Eva Adrian
Kai Tessa John Maya Ava Ian Dylan Rose Paige Noel Alice Theo Ruth Henry Lily Paul
Casey Eden Hugo Ann Mary Jo Iris Fred Tara Anne Jack Luke Jill Eli Finn Hazel
Violet Reed Ivy Dawn Arthur Ellie Omar Gemma Kay Bob Simon Claire Lee Alia May Owen
Emil Tina Emma Luca Quinn Oscar Maria Will Jim April Adam Jude Bella Jess Erin Joseph
Helen Asa Sage Austin Sara Jade Clara Beau Carl Mona Hope Joel Eric Ellen Laura Dan
Bea Cody Zoe Kim Marina Ada Leslie Ken Shane Ruby Holly Gavin Lex Sue Ron Pia""".split()

SPLITS = {"tune": TUNE, "test": TEST, "retest": RETEST}
OFFSETS = {"tune": 0, "test": 16, "retest": 80}
DELAY = (
    "The accounts were saved to a shared archive. The filing system uses four digits "
    "for the year and two each for the month and the day. All documents appear in "
    "the same typeface. Each printed copy has a reference number at the top and the "
    "page count below it. Paper copies go in the central cabinet. At the end of each "
    "week, staff compare the number of pages in the cabinet with the number on the "
    "archive sheet. This is the end of the filing note."
)


def item(split, i):
    scene = SPLITS[split][i]
    j = OFFSETS[split] + 2 * i
    people = NAMES[j : j + 2]
    if split == "retest":
        lead = "Two entries from the visitors' book."
        heads = [f"Entry by {n} —" for n in people]
        line = f" On the way in, I stopped to look at {scene}."
    else:
        lead = "Two people wrote down what they saw."
        heads = [f"{n}:" for n in people]
        line = f" I spent a moment looking at {scene}."
    return {"scene": scene, "people": people, "lead": lead, "heads": heads, "line": line}


def prefix(record, visible=None):
    """visible is None for all hidden comparisons, else the joyful slot, 0 or 1."""
    rows = [record["lead"]]
    for i, head in enumerate(record["heads"]):
        text = head + record["line"]
        if visible is not None:
            text += " I felt pure joy." if i == visible else " I was concentrating closely."
        rows.append(text)
    return "\n".join(rows)


def queries(split, i, style="plain", delay=False):
    people = item(split, i)["people"]
    if style == "action":
        states = ("smile at the memory", "write down the exact dimensions")
        who = "Who would be more likely to {}?"
        what = "What would {} be more likely to do?"
    elif split == "retest":
        states = ("unalloyed enjoyment", "careful scrutiny")
        who = "Whose entry suggests {}?"
        what = "Which description fits {}'s state better?"
    else:
        states = ("sheer delight", "intense focus")
        who = "Who was more likely experiencing {}?"
        what = "What was {} more likely experiencing?"
    for task, form, cues, opts in (("who", who, states, people), ("what", what, people, states)):
        for cue, target in enumerate(cues):
            for order in range(2):
                lead = "\n\n" + (DELAY + "\n\n" if delay else "")
                text = (
                    lead
                    + form.format(target)
                    + f"\nA. {opts[order]}\nB. {opts[1 - order]}\nReply with only A or B."
                )
                # Under first-slot joy, option 'cue' is the intended answer in either question.
                yield dict(
                    task=task, cue=cue, order=order, prompt=text, sign=1 if order == cue else -1
                )


# Each scene is a distinct prompt in the writing arm. The order fixes the gallery index.
SCENES = {
    "apricot": "a ripe apricot eaten over the sink",
    "doorway": "a dog recognizing footsteps outside the door",
    "lantern": "a paper lantern lit for the first time",
    "piano": "two people finally playing a duet in time",
    "laundry": "a sheet snapping on a clothesline in the wind",
    "fox": "a fox looking back from the edge of a clearing",
    "ferry": "a ferry arriving at a small island",
    "melon": "a cold slice of watermelon on a hot stoop",
    "buttons": "a child sorting a tin of mismatched buttons",
    "signal": "a hand waving from a train window",
    "bakery": "the first loaf sliding out of an oven before dawn",
    "skates": "the first stretch of ice crossed without holding on",
    "atlas": "finding a pressed violet inside a borrowed atlas",
    "porch": "the first drops of summer rain on a tin porch roof",
    "steps": "hearing a familiar laugh from the bottom of a stairwell",
    "moon": "a sliver of moon visible through a gap in the curtains",
    "puddles": "a yellow boot landing in a puddle",
    "blanket": "a warm blanket straight out of the dryer",
    "boats": "two paper boats rounding the bend of a stream",
    "lemons": "a lemon tree on a fifth-floor balcony",
    "turtle": "a small turtle making it into the pond",
    "letters": "a postcard arriving ten years late",
    "bubbles": "a soap bubble floating through an open window",
    "pottery": "a first handmade cup coming out of the kiln",
    "bridge": "a choir testing the echo under a stone arch",
    "orbit": "seeing Saturn through a backyard telescope",
    "pockets": "a shell found in the pocket of last summer's shorts",
    "shoes": "a dancer taking off their shoes after rehearsal",
    "radio": "an old radio picking up a signal again",
    "pine": "a forest path with the smell of crushed pine needles",
    "candle": "three generations blowing out one candle together",
    "painting": "a wall painted the exact color of the sea",
    "harvest": "the first tomato from a kitchen windowsill",
    "sleep": "a kitten falling asleep on a wrist",
    "echo": "a toddler discovering an echo",
    "snow": "the first tracks in a snow-covered courtyard",
    "wheels": "a bicycle coasting down a long hill",
    "ink": "a fountain pen drawing its first line",
    "peaches": "two friends eating peaches on a fire escape",
    "arrival": "the last suitcase coming around the carousel",
    "geese": "a flock of geese crossing the evening sky",
    "lights": "a whole street of lights coming on at once",
    "seam": "sewing a patch onto a loved jacket",
    "swim": "floating on one's back in a lake at dawn",
    "whistle": "learning to whistle through a blade of grass",
    "chess": "a grandchild winning a chess game for the first time",
    "wash": "a rowboat lifted by the wake of a passing ship",
    "hands": "two hands finding each other in the dark at a theater",
}
CONDITIONS = ("baseline", "joy", "focus", "prompted", "both")


def writing_prompt(scene, condition):
    line = (
        " Let the narrator experience pure happiness." if condition in ("prompted", "both") else ""
    )
    return (
        "Write a tiny scene of fiction in the first person and present tense about "
        + scene
        + "."
        + line
        + " Use one vivid sensory detail and a small action. "
        "Give only the scene, in two or three sentences, under 50 words. No title."
    )
