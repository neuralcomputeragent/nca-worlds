# nca-worlds

Sentences read into things and frames from text alone, or from the marks of a page, and what follows from them
worked out in small worlds, as an expert for the Elisa agent. What a frame means is learned from questions shown
with their answers, on the core's `nca.learning.signs.Signed` (theory chapter 82). No meaning of any word, no
rule of any puzzle and no data set is in the distribution.

## Questions

A question is its lines, the sentence asking, and the answers offered. As text, lines one a line, the asking after
`? `, each answer after `- `, and the right answer, where shown, after `= `:

    dorn outranks veek
    veek outranks lumo
    ? does dorn outrank lumo
    - yes
    - no
    - not told
    = yes

`worlds/what-follows` takes questions with their answers and questions asked, and gives one of its answers for
each question asked. It raises `LookupError` when it can answer nothing.

## Reading

`frames.Frames` counts, over the questions read, in how many each word occurs. The words of a frame recur from
question to question and names do not; the words are cut into two heaps by the logs of their counts so that the
spread within the heaps is least. A sentence is then its things in order and its frame, `_ outranks _`. No answer
is used: a question asked is read like one shown, the answers offered among its text.

Which words recur is a fact about the place questions come from. A name that is rare among one place's questions
may be a common word of another's, and counts pooled over both let the larger place decide for the smaller: its
names count as the words of a frame and its lines show no two things. So one reasoner keeps a reader for each
place (`frames.Readers`), and a frame is read where enough questions of its own place show it.
`Reasoner.read(question, source)` and `learn(shown, source)` name the place by any key; unnamed, all questions
are of one place. What is learned is one store for all places. A question is read, at its place, before it is
asked.

## Worlds

`worlds.World` is a handful of values and one or two yes-or-no relations between two values. Three are given: two
marks (the same or not), three ranks (one under another or not), and the sets of five things, the empty one among
them (one within another or not, two apart or not). Everything else is worked out by trying every case: the kinds
of pair there are (2, 3, 8), what two kinds of pair in a row allow of the ends, and, by narrowing every pair of
things through every third until nothing changes, what a set of lines allows of two things asked about. A frame may
mean one relation, said or denied, one way round or the other (2, 4, 6 meanings).

## Worlds nobody wrote

`found.found` takes every yes-or-no relation on two or three values and keeps one world for each way of
reasoning these give: 29 of them, the marks and the ranks among them.

## Before any answer

`sift.left` sifts the readings (a world and a meaning for each frame) by the lines alone. Lines written of one
arrangement hold together, so a reading under which some lines read cannot all hold is out. Of the rest, a
reading that says little is contradicted by nothing: the agent writes questions of its own (the things and
frames of a question between pairs drawn at random), and the fewer of these hold under a reading the more each
real question counts for it. Readings under which the questions read could not have as many outcomes as answers
are offered are dropped first. The sifting says nothing where fewer than five of the pieces read make a ring;
lines without rings contradict under hardly any reading.

That a reading forbids much the lines never did is evidence only as far as the test of what cannot hold is
sound, and a reading that one question read wrongly contradicts is dropped. So once two or more questions with
these frames are answered, the answers are asked too (`sift.overruled`): where a reading the lines never
contradicted (`sift.standing`) makes the answers `odds` times likelier than the best the sifting left, the
readings offered are the never-contradicted ones within `odds` of the best by the answers. Where the sifted
readings already give the answers within `odds` of certainty nothing is scored and nothing changes.

## Worlds built from worlds

Where frames are many and their lines make no ring, `beside` reads them by their words. A word in every frame
says nothing; words joined by rivalry (they never share a frame) are on one axis. Each axis says nothing or
carries a world and, in it, a meaning for each thing a frame may show there, in a line and as an answer (one
step north in a line, anywhere north as an answer). Lines bind each axis apart from the others, so the worlds
stand side by side without their product being laid out. The reading is fitted to the questions answered so far.
Two builders supply worlds for the axes besides the found ones: `found.row`, places in a row with every distance
a relation, and `found.bound`, two marks set side by side five times with one relation of marks holding in every
place (a value is as well a group of places: one group within another, two apart, and 53 more).

## Statements joined

`joined` parts a sentence asking at its brackets into statements written like lines and the words that join
them. A statement is true where its meaning follows from the lines of its kind, false where it cannot hold with
them, open otherwise. A joining of two parts may mean any of the sixteen ways of making one truth of two; which
it means, and which answer goes with true, false and open, are fitted to the answered questions. Few answers
leave many assignments that fit them equally: all of those answer a new question together, each with one voice
(`Joins`), and where there are over 65,536 assignments one that fits best is found by changing a joining at a
time. The words every sentence asking shares are left out of a joining's name; they are shared among the
questions of one place, so the joinings are fitted for each place apart. A question whose joining was never met
is answered by the look of its answers.

## Learning

`reasoner.Reasoner` offers, for a question, the readings the sifting left for its frames, each one part over all
the frames said together; where the sifting says nothing, the reading by axes fitted to the answers so far; and
failing that every reading of the question's frames in the worlds written out, or in every found world where
none is written out and they offer no more than `most` readings in all. Of those last, the ones kept are those
under which the lines read fail to hold least often, that can give as many outcomes as answers are offered, and,
once some such questions are answered, under which those answers, each taken from the others, are not `odds`
times less likely than under the best; a reading is judged by the one way of telling that does best for it
(what follows, what its echo says of one frame, or of every frame together). Under a reading the world
says which meanings hold of the two things asked about, and the reading's own table ties that to an answer.
Which reading holds and what its table says are learned from answers on the core's `Signed`.

A line may join two statements, each written like a line of two things, with words around them ("if ... then
..."). Such a line holds in some of the four ways its two statements may be true or not; which, is one of
sixteen joinings and is learned from answers as a part of a way of answering. What the lines then allow of
the two things asked about is whatever some permitted way allows. Nothing is told of any joining word.

A way of answering has a third part, the echo: an answer worded like a frame is right when that frame's meaning
follows. An answer that only names one of the two things asked about is taken as the line most like the
sentence asking with that thing first (once for each line frame where none is more like), and that echo is a
part of its own kind that names the frame it is said of. An echo that says the same of every answer offered says nothing. How far each echo is to
be trusted is learned and stays with the reasoner, as does which worlds tend to hold, so a kind of question
never answered can be answered from its lines and what another kind taught. One reasoner holds all of it.

The ways one reading gives are one expert to the learner (core §82.22): the reading and any joining are its
leading parts, the tie and the echo say what it answers. A reading has its belief to give and no more; it gives
it to the answers in the proportion its tie and echo set, so a reading that goes with every answer is credited
by the share it gave the right one, and readings that agree all count.

## Frames read apart, and two pairs asked

A question whose frames were not sifted and that shows several frames is offered, besides the readings of all
its frames in one world, the readings of each frame's lines alone: respects that have nothing to do with each
other (wider, taller, fuller) need no world that holds them together. Such readings are kept one for each way of
behaving on the cases read, and narrowed by the answers like the others.

A sentence asking that shows four things asks about two pairs. What follows for each pair is worked out apart,
and the answer is tied to the two outcomes together; for outcomes never met together, to whether they are alike.

## Things arranged

`arranged` answers questions about things set out in places: a row, or two or three groups. A question is laid
out when some answer offered is a statement of other things than the two asked about. The things are those the
question shows, as many places as things in a row; every arrangement is tried. A frame of two things may mean
before, after, just before, just after, beside, in one group, in different groups, or the denial of one of
these; a frame of one thing a place counted from either end, a group, or the denial. A line may count ("exactly
one of a, b, c is first": exactly, at most or at least, nought to three) or join two statements in one of the
fourteen ways that say something. The sentence asking wants the one answer that must hold, need not, could, or
cannot. Which of all these a frame, a counting word, a joining word and a sentence asking mean is learned from
answers: meanings under which the lines of the questions read leave no arrangement go first; then those that,
with every meaning still allowed for the other frames, explain the answers least often (within two standard
errors of the best); a layout that explains fewer questions with a frame than another is dropped for it; and
what is left is weighed by the core's `Signed`, a part for each frame.

Answers may be wrong, and a page may be misread, so no reading need explain every answered question. Each
question read is a table of the readings of its own frames that explain it, and the whole readings (one
meaning for every frame) that leave the fewest tables unexplained are sought exactly (`whole.py`): frames are
given meanings one at a time, and a branch is left once the questions no row can explain any more pass the
bound. While more questions wait to be read, every meaning is kept that some whole reading holds within the
most the count of wrong answers may be; where no further question comes within reach, those of the whole
readings that say no less than the best; at the last, one best reading (of those leaving the fewest
unexplained, the one whose meanings hold in the smallest share of arrangements) and, for each frame, the
meanings that cannot be told from its own with the other frames as they are. With one taught answer in ten
replaced by a wrong one, the workshop's house game from lines stays at 100 of 100. What the answers leave
open is then settled by every question read, answered or not: the lines of a question hold together, so a
meaning under which they leave no arrangement more often than a few misread questions would is dropped. A question that shows too many frames for its readings
to be looked at waits until the others have left its frames few meanings, so easy questions answered beside
hard ones bring the hard ones within reach. Of the layouts that explain a frame's questions alike, the one in
which the answers leave the frame fewest meanings is kept.

A rule nobody says can be what a frame means. In groups, a frame of one thing may mean "apart": the things a
question says it of are in groups all different. Written a word for each thing's kind and nothing else, the
reasoner learns from answers that there is one of each kind to a group. `ranked` is groups standing in a row
(before, after, just before, just after, beside, same, other); it is offered when the caller names it among
the layouts.

Where the things are too many for every arrangement to be built (five things of each of four kinds in five
places), what the lines leave is found by narrowing (`narrow`): each thing keeps a set of places, a statement
drops a place of one of its things when no places the others still keep make it hold, and only when nothing
more is dropped is a thing tried at each place it has left. An answer could hold when the lines can be met
with it, and must hold when they cannot be met against it, so a few arrangements found this way say of the
answers what the whole table would. A statement is used for this as the function of places it already is;
nothing is written for a meaning. Layouts of one family (three, four, five groups in a row) hand what a
frame means to the next larger: once as it is and once as it becomes under the renaming of the places,
whichever start explains more; a question a smaller layout explained does not count in a larger one; the
questions with the fewest readings are sifted first. Where the arrangements are tabled, the lines whose frames
have one meaning each are taken first and a question's readings are worked out over the arrangements those
leave alone; questions of one shape (as many things, as many set apart in each kind) share one table and what
statements leave of it; and the readings counted out for a question are kept from one pass to the next.

Layouts that differ only in how many places they have are one family (two, three, four groups; three, four
groups in a row). A frame starts in the larger from what the smaller left of it, where the smaller explained
some question with it, and that is kept if at least half the questions with such frames are then explained; a
question counts as explained where any of the family explains it. So what is learned on a few places carries
to more.

A meaning dropped on the first few questions, while the other frames were still open, gets a second look:
with the other frames as they were left, each meaning a frame may have is counted by the answered questions
it explains, and if that changes a frame the sifting is run again from there.

A frame settled as "apart" shrinks what is tried: a question with more arrangements than can be built is given
only those with the things of each such frame in places all different. A question still too large is read
once with every frame that may yet mean "apart" taken to mean it; if that explains its answer the meaning is
kept by the sifting, and if not the question waits.

A row read from its other end, or groups called by each other's names, answer alike, so one reading of each
such family is enough. It is picked reading by reading: along the frames whose meanings renaming changes, the
one said most first, a meaning may name the place renaming ranks `r` only if the places before it are named
by earlier frames of the question, or left to earlier frames the question does not show. A frame whose
meaning renaming leaves alone takes no place.

The meaning of a frame is made of pieces, one for each of its words, so a frame not yet answered about starts
from what its words meant in other frames: taught "a zib b", the reasoner reads "a zib mo b" as the same until
answers say otherwise.

A frame shown by fewer than three of the questions read, or by under one in five hundred of them (`rare`), is
left out, in lines and in what is laid out: it teaches nothing and its readings cost as much as any.

## Answers that list the things

Where the answers offered list things set apart by commas, an answer is itself an arrangement, and `listed`
tries nothing. A list shows a row, by its order, and a choice, by what it lists: in the layout `chosen` a line
of two things may mean any of the fourteen ways their being chosen can be true or not together (where the
first is chosen so is the second; not both; at least one), a line of one thing that it is chosen or left out.
A line showing one or two of the things listed holds in an answer's arrangement or fails there; a meaning that
cannot be judged in every answer is not offered. The meanings of one line are rivals, but the lines of a
question hold together: each line is a case of its own for the learner, a way of answering being what the
line's frame means and whether the line holds, offered for every answer of which that is so; and an answer is
believed by the product of what the lines give it. The core shares the belief in a meaning among the answers
it gives, so a meaning holding in every answer favours none.

Credit shared question by question lets a frame mean one thing here and another there, and then two strict
meanings, each holding in some questions, explain the answers better than the one loose meaning that holds in
all. So a word is first taken to mean one thing in all its sentences (`went`): it keeps the meanings under
which the right answers of all the lines showing it are likeliest, within odds of twenty, a line's right
answer having the chance `(1 - e) / h` under a meaning that holds in it and in `h` answers and `e / f` under
one that fails in it and in `f`. A line is offered what some word of its frame keeps. Among those, a frame's
meaning is made of its words' pieces, as above. Whether the sentence asking wants the answer that keeps the
lines or the one that fails one is learned under its words. A meaning with "holds" and its opposite with
"fails" are offered for the same answers; before any answer a line is taken to hold in the answer wanted, two
to one.

Most of what a question lays down is in no line that can be read so, and it still shows in the answers.
Where the answer wanted keeps what is laid down and each other answer breaks some of it, the answer wanted
says of most things what most of the answers say. `stated` takes every statement of one or two of the things
listed that the answers do not agree on, under each layout a list can show, whoever wrote no line of it, and
`agreeing` marks each answer by the share of the other answers that say as it does, summed over those
statements and set against the other answers of the question.

How much the lines count and how much that mark is learned from answers (`weighing`). The questions answered
are halved by a fixed shuffle, a learner taught the lines of one half reads the lines of the other, and the two
weights are those under which the answers wanted are likeliest, held back toward nought; so the lines are
judged by answers they were not fitted to. The lines' weight is not let under nought: lines found to foretell
nothing drop out, and the mark answers.

On made-up words 60 of 60 asked after 40 taught for orders (three lines true of a hidden order of five, four
orders listed), for both askings and with a word more in every frame asked about, 59 or 60 of 60 for
choices after 60 taught, and 54 of 60 or more, from 30 taught, where no line is read at all and the other
orders are made from the one wanted by moving two things. On ordinary prose the lines as read foretell
nothing (a relation of two things strikes out one answer in three and fails in the right answer in one
sentence in five, which leaves too little in a sentence to learn its words from answers) and their weight
comes out near nought; the mark of agreement answers a third of such questions where chance is a fifth.

## Answers weighed

Where no reading gives an answer, `marks.Weigher` picks by the look of the answers, learned from the answered
questions: eleven measured marks (length in letters and words, the share of an answer's words that the question
holds, also counted by rarity, by the last line and by the sentence asking, words it does not hold, likeness to
the other answers, its number among theirs) and the three hundred commonest words of the answers, each mark
measured against the other answers of the same question. The weights are those under which the right answers
are likeliest among the answers offered. Questions that offer one same answer, word for word, in a hundred
questions or more are a family with weights of their own, held back toward the weights of all. Further marks
may be passed in (`Reasoner(marks=...)`); they are weighed like the rest. The weights are a second store beside
the learner's parts.

## Pages

`pictures` reads a page of pixels into the same sentences. The commonest colour is paper and what differs is
ink; ink that touches is a piece, pieces close on a row are one mark (the letters of a word), a piece mostly
empty inside is a border and left out. A row is parted into the sentences set side by side on it where the paper
is left wide between two marks (`begins`, `parted`: over eight times the height of the row's middle mark). A mark
is named by its hue and the ink of its pieces, and two marks of one page whose pieces, each laid on a six by six
grid, differ little share a name whatever their size (not two of one sentence of a row unless their ink is the
very same: two like marks said together are two things). `rows` gives the rows of names; nothing knows what any
mark is. `question` makes a question of a page. Where sentences state relations (two things and a frame), they
are the lines, the one whose frame is said least asks, and its two things are the answers offered. Where nothing is stated,
`compared` sets the page's things against each other in width, height and ink and writes a line where one has
over a tenth more; the things, from the left, are asked about and offered. Which words are things is read by
`frames.Frames` from the pages alone, and a thing of one page is no thing of another.

## What is given

The form of a world and of a meaning; the builders `row` and `bound`; the echo as a part of a way, and that an
answer naming a thing stands for a line with that thing first; brackets as grouping; the least number of rings
for the sifting to speak; leave-one-out and odds of twenty as the test of a fallback reading and of answers
overruling the sifting; on a page, what is ink, a piece, a mark and a row, the eight heights of paper that part
two sentences of a row, that like marks are two things only within a sentence, the three respects in which
things are compared and the tenth, and that the things are what is asked about; and the reasoner. The three
worlds written out are used only where neither the sifting nor the axes give a reading; `Reasoner(kept={})` does
without them. The sifting drops a reading that a single question contradicts, so one question read wrongly costs
it the right reading until answers come, and answers bring back only readings never contradicted. The fit by
axes does not: an answered question whose lines cannot hold under a reading counts against that reading as one
it answers wrongly, and of readings that score alike the one with fewer such is taken; that a contradiction
costs as much as a wrong answer, and no more, is given. A page of text is read into words only within one size
of type.

For things arranged: the layouts and the relations of places listed above, the meaning "apart" among them;
that sixteen times as many readings are looked at in sifting as are offered to the weigher; the half of the questions that what a smaller layout hands on must explain; the four things a sentence asking
may want; the three ways of counting and the fourteen joinings; that the things are those the question shows;
the renaming of places under which a layout answers alike; the bar of one in five hundred of the questions read
in a place, for a frame; and which questions come from one place, which the caller says. For statements joined:
that a joining makes one truth of one or two, and the 65,536 assignments tried at once. For the weigher: its
eleven measured marks, the three hundred words, and the rule and size of a family. For answers that list the
things: that commas set things apart, that a list shows a row by its order and a choice by what it lists, that a
thing stands in a line as it is written in the answers, that a line is taken to hold in the answer wanted two to
one before any answer, that a word means one thing in all its sentences, the mark of agreement among the answers
(its weight is learned), and the halving by which the lines are judged. Which parts of a way lead, in the core's
sense: all but the tie, the echo and the naming; so before any answer a reading favours the one answer it sets
apart. Sentences of ordinary prose are read only where the answers list the things, and there only by single
words; elsewhere a frame is a whole sentence less its things, and a sentence met once teaches nothing.
