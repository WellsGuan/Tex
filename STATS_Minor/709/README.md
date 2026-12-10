# STAT 709 notes and final review

The existing notes entry point remains `../main_STAT.tex`; compile from
`STATS_Minor` with:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main_STAT.tex
```

The resulting PDF contains the existing notes and a review of Lectures
5--22. The revised Lectures 5--10 and new Lectures 21--22 are in
separate files in this directory's TeX folder. Lecture 11 remains
integrated into the Delta-method and estimator-normality subsections
of the existing estimation notes. The review guide and checklist
cover all eighteen lectures in order.

Priority colors are red (high), blue (mid), and green (optional / not
examined). Both high and mid can be examined unless a specific exemption
is stated. The review guide and final checklist distinguish study
recommendations from the instructor's examination exemptions.

Sources: the Fall 2026 course pages, the available PDFs for Lectures
6--20, and the supplied Lectures 21--22 PDFs. The Lecture 5 course page
supplies the material for that lecture. New scope checks were made on
2026-12-09. In that edition, Lectures 18--20 and
Lecture 17 community detection are optional; Lecture 12 Section 4 and
linked Exercises 3, 4, 6 are study material. The Lecture 21
Neyman--Pearson and MLR proofs and the Lecture 22 scalar Wilks and
Pearson degrees-of-freedom proofs are optional as labeled in those lectures.
The guide covers the supplied lectures and does not assert a complete
final-exam syllabus for the whole course.

Main elementary results include proofs and explicit assumptions.
External deep inputs are identified where used; these include
Laplace-transform uniqueness, Berry--Esseen, Talagrand, Gaussian
comparison, sharp random-matrix limits, and sharp minimax lower bounds.
Their full general proofs are not presented as completed in these notes.
