# DevLex Concept Catalog Expansion — Book and Aesthetic Design Sources

Goal: expand the verified 300-concept catalog to **3,000 concepts** while keeping
the six existing domains stable (`ai_agent`, `software_engineering`,
`frontend_architecture`, `visual_design`, `ui_ux`, `community_slang`).

## Domain budget

| Domain | Current | Target | Primary source themes |
|---|---:|---:|---|
| `ai_agent` | 50 | 500 | AI/LLM agents, evaluation, orchestration, retrieval, inference |
| `software_engineering` | 50 | 500 | architecture, patterns, quality, DevOps, testing, data |
| `frontend_architecture` | 50 | 500 | rendering, components, state, CSS architecture, performance, browser |
| `visual_design` | 50 | 500 | aesthetics, color, typography, composition, grids, visual styles, motion |
| `ui_ux` | 50 | 500 | usability, interaction, IA, accessibility, forms, navigation |
| `community_slang` | 50 | 500 | real developer/designer jargon, team slang, abbreviations, memes |

## Book and open-source seed bank

### Aesthetics, visual design and typography

- *Universal Principles of Design* — William Lidwell, Kritina Holden, Jill Butler
- *The Design of Everyday Things* — Don Norman
- *The Elements of Typographic Style* — Robert Bringhurst
- *Thinking with Type* — Ellen Lupton
- *Grid Systems in Graphic Design* — Josef Müller-Brockmann
- *Interaction of Color* — Josef Albers
- *Refactoring UI* — Adam Wathan, Steve Schoger
- *Laws of UX* — Jon Yablonski
- *Atomic Design* — Brad Frost (free web edition)
- *Design Systems* — Alla Kholmatova
- *Material Design 3*, *Apple Human Interface Guidelines*, *Fluent 2*, *IBM Carbon*, *Ant Design* — public design-system docs
- MDN Web Docs: CSS layout, typography, color, motion, responsive design
- WCAG 2.2 / WAI-ARIA guidance — accessibility principles and patterns

### UX, interaction and frontend design

- *Don't Make Me Think* — Steve Krug
- *About Face* — Alan Cooper et al.
- *Designing Interfaces* — Jenifer Tidwell
- *Web Form Design* — Luke Wroblewski
- *Every Layout* — Heydon Pickering, Andy Bell
- *Inclusive Components* — Heydon Pickering
- *Accessibility for Everyone* — Laura Kalbag
- *Frontend Architecture for Design Systems* — Micah Godbolt
- *CSS: The Definitive Guide* — Eric Meyer, Estelle Weyl
- *Responsive Web Design* — Ethan Marcotte

### Software architecture and engineering

- *Software Architecture: The Hard Parts* — Neal Ford et al.
- *Fundamentals of Software Architecture* — Mark Richards, Neal Ford
- *Designing Data-Intensive Applications* — Martin Kleppmann
- *Refactoring* — Martin Fowler
- *Domain-Driven Design* — Eric Evans
- *Site Reliability Engineering* — Google SRE (free online)
- *The Architecture of Open Source Applications* — free online
- SWEBOK, SEBoK, CNCF landscape, Twelve-Factor App, public architecture guides
- MDN, Microsoft Azure Architecture Center, AWS/Azure/GCP public docs

## Extraction and provenance rules

1. Extract term names, aliases, related/confusable concepts, chapter/section/index
   positions and source metadata; do not copy book prose verbatim.
2. Write original concise definitions and Chinese translations; mark unattended
   AI drafts as `status: candidate` until reviewed.
3. Keep provenance fields: `source`, `book_title`, `author`, `edition`, `chapter`,
   `page`, `license`, `language`.
4. Deduplicate against the existing 300 concepts; reuse canonical IDs where the
   concept already exists.
5. Do not overwrite `data/concepts/` for reproduction of v1/v2 results; write the
   expanded catalog to `data/concepts_v3/` first.
6. After review, generate AI-simulated vague user queries with
   `python/devlex_ml/generate_ai_queries.py`, apply leakage/near-duplicate filters,
   and hold out as the harder v3 benchmark.

## Copyright note

Book indexes, terminology and factual concept names are used for discovery;
definitions, examples and explanations must be rewritten in original words.
Publicly licensed sources retain their attribution and license notices. Access
to copyrighted books is required from the user's licensed copies.
