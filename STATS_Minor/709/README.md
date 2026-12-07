# STAT 709 notes and final review

The existing notes entry point remains `../main_STAT.tex`; compile from
`STATS_Minor` with:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main_STAT.tex
```

The resulting `../main_STAT.pdf` contains the complete existing notes,
the ordered Lectures 11--20 review guide, and the added chapters here.
Lecture 11 is integrated into `../tex/Estimation.tex` at the matching
Delta-method and estimator-normality subsections. Lectures 12--20 live
in `tex/`, using the existing section/subsection/theorem structure.

Priority colors are red (high), blue (mid), and green (optional / not
examined). Both high and mid can be examined unless a specific exemption
is stated. The review guide and final checklist distinguish study
recommendations from the instructor's examination exemptions.

Sources: the supplied Lectures 11--20 PDFs and the instructor's Fall 2026
lecture pages, checked 2026-12-07. In that edition, Lectures 18--20 and
Lecture 17 community detection are optional; Lecture 12 Section 4 and
linked Exercises 3, 4, 6 are for understanding and not directly tested.
The guide covers the supplied lectures and does not assert a complete
final-exam syllabus for the whole course.

Main elementary results include proofs and explicit assumptions.
External deep inputs are identified where used; these include
Laplace-transform uniqueness, Berry--Esseen, Talagrand, Gaussian
comparison, sharp random-matrix limits, and sharp minimax lower bounds.
Their full general proofs are not presented as completed in these notes.
