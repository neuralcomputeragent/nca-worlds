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

## Learning

`reasoner.Reasoner` proposes, for a question, every reading: a world and a meaning for each frame of its lines.
Under a reading the world says which meanings hold of the two things asked about, and the reading's own table ties
that to an answer. Which reading holds and what its table says are learned from answers; a reading is kept whole,
starts from what its world and its frames' meanings were worth before, and is found by the words its questions
share, so the kind of a question is not told.

## What is given

The three worlds, the form of a meaning, and the reasoner. A kind of reasoning that needs other values or
relations (places on a plane, say) needs a world added. The readings of one question number the meanings to the
power of its frames; a world that would offer more than `most` readings of a question is left out of it.
