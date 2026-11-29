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

## Learning

`reasoner.Reasoner` offers, for a question, the readings the sifting left for its frames, each one part over all
the frames said together; where the sifting says nothing it offers every reading of the question's frames in the
three worlds written out. Under a reading the world says which meanings hold of the two things asked about, and
the reading's own table ties that to an answer. Which reading holds and what its table says are learned from
answers on the core's `Signed`. A tie is also made of whether it agrees with the echo: an answer worded like a
frame is right when that frame's meaning follows. How far the echo is to be trusted is learned and stays with the
reasoner, so a kind of question never answered can be answered from its lines and what another kind taught.

## What is given

The form of a world and of a meaning, the three worlds written out (used only where the sifting says nothing),
the echo as a piece a tie may be made of, the least number of rings, and the reasoner. Only worlds of one
relation on up to three values are found; sets and places on a plane are not among them. A question is read in
one world; one that mixes kinds of statement is not parted. Where the sifting is wrong and speaks, answers cannot
overrule it.
