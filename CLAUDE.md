# CLAUDE.md — spectral-cognitive-labor

`AGENTS.md` es un symlink a este archivo (OpenCode y Codex leen el mismo texto).
El estado científico detallado está en `STATUS.md` y `README.md`; este archivo
solo orienta.

## Qué es y con quién

Reanálisis computacional y espectral, hecho por Thomas Chisica, del experimento
de Edgar Andrade-Lotero y Robert L. Goldstone (2021, PLOS ONE,
doi:10.1371/journal.pone.0254532). El diseño, la recolección y los datos son de
los autores originales. Con Andrade-Lotero; Esteban Vargas Bernal como revisor
matemático propuesto (rol no acordado todavía, ver `STATUS.md`).

Repositorio relacionado, solo lectura: `foraging_trucks` (de Andrade), clonado
junto a este en `~/Projects/research/` (Mac) y `/home/ubuntu/projects/` (VPS).

## Pregunta o entregable

Contraste M0–M3 (ver `docs/MECHANISM_PROPOSAL.md`) → paper de 6 páginas para
CogSci 2027 (cierre estimado 1-feb-2027); memo de una página proponiendo el
brazo con agentes LLM en `foraging_trucks`.

## Próxima acción (Notion, 24-sep-2026; fecha 1-oct)

Pedir la reunión para fijar el protocolo del contraste; cerrar IC2S2 y el memo
pendiente. Trozo propuesto por Hermes: correo de cuatro líneas a Andrade
pidiendo 30 minutos solo para el protocolo; IC2S2 y el memo en un correo
aparte. Para Esteban (fecha 28-sep): llevar `docs/MECHANISM_PROPOSAL.md` con el
resultado de recuperación a la próxima sesión. Los agentes redactan; nunca
envían correos.

## Lecturas (código de Supernote)

- Andrade-Lotero y Goldstone (2021), *Self-organized division of cognitive
  labor*, PLOS ONE, doi:10.1371/journal.pone.0254532. En la Manta está en
  `30_PAPERS` con tinta; código numérico por confirmar.
- Goldstone, Andrade-Lotero, Hawkins y Roberts (2024; en línea 2023), *The
  Emergence of Specialized Roles Within Groups*, Topics in Cognitive Science,
  doi:10.1111/tops.12644. Código por confirmar.
- 22.22 Smaldino (2023), *Modeling Social Behavior* — carril de trabajo; su
  entregable es el memo a Andrade.
- Revisión de literatura ya hecha: `docs/LITERATURE_REVIEW_2026-09-10.md`,
  `docs/LITERATURE_EXPANSION_AND_AUDIT_REVIEW.md`, `docs/literature/`.

## Cómo correr los tests

```bash
python3 -m venv .venv-audit
.venv-audit/bin/python -m pip install -r requirements-audit.txt
.venv-audit/bin/python -B -m unittest discover -s tests -v
```

La auditoría registrada usa solo `-p 'test_temporal_repair.py'` (ver `README.md`).

## Reglas

- Foco del doctorado: evaluación y fidelidad de LLMs. Este proyecto se cierra
  con el contraste y el paper; no se amplía.
- No abrir proyectos nuevos desde aquí (el brazo LLM en `foraging_trucks` es un
  memo, no un proyecto, hasta que Andrade diga otra cosa).
- No atribuir a Thomas el diseño ni los datos del experimento.
- Los resultados históricos se conservan; no se reescriben ni se "revalidan"
  sin decirlo.
- Todo lo visible en archivos nuevos, en español.
