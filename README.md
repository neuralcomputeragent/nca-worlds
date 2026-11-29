# nca-worlds

Sentences read into things and frames from text alone, and what follows from them worked out in small worlds, as
an expert for the Elisa agent. What a frame means is learned from questions shown with their answers, on the
core's `nca.learning.signs.Signed` (theory chapter 82). No meaning of any word, no rule of any puzzle and no data
set is in the distribution.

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
it means, and which answer goes with true, false and open, are fitted to the answered questions.

## Learning

`reasoner.Reasoner` offers, for a question, the readings the sifting left for its frames, each one part over all
the frames said together; where the sifting says nothing, the reading by axes fitted to the answers so far; and
failing that every reading of the question's frames in the worlds written out. Under a reading the world says
which meanings hold of the two things asked about, and the reading's own table ties that to an answer. Which
reading holds and what its table says are learned from answers on the core's `Signed`. A tie is also made of
whether it agrees with the echo: an answer worded like a frame is right when that frame's meaning follows. How
far the echo is to be trusted is learned and stays with the reasoner, so a kind of question never answered can
be answered from its lines and what another kind taught. One reasoner holds all of it.

## What is given

The form of a world and of a meaning; the builders `row` and `bound`; the echo as a piece a tie may be made of;
brackets as grouping; the least number of rings for the sifting to speak; and the reasoner. The three worlds
written out are used only where neither the sifting nor the axes give a reading; `Reasoner(kept={})` does
without them. Where the sifting is wrong and speaks, answers cannot overrule it. A question asking about two
pairs at once is not read.
