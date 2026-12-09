# Changer les fiches dans le notebook

Le notebook utilise par défaut les fiches Zenodo 2026.1. Une livraison récente
requiert **GenPatientProfile 0.1.2 ou ultérieur** et l'export des réponses du
résolveur officiel `recode-icd`. L'archive des fiches seule ne contient pas cet
export : sa préparation est décrite dans le
[guide GenPatientProfile](https://github.com/24p11/GenPatientProfile/blob/main/docs/code-cards.md).
Les fiches et les codes des scénarios ne sont pas modifiés.

Après publication de GenPatientProfile 0.1.2 sur PyPI, le mainteneur actualise et
commite le verrou :

```bash
uv lock --upgrade-package GenPatientProfile
uv sync --group notebook --locked
```

Avant publication, pour tester les deux dépôts voisins, installer temporairement
la version locale, puis lancer Jupyter directement (un `uv run` resynchroniserait
le verrou 0.1.1) :

```bash
uv sync --group notebook --locked
uv pip install --no-deps -e ../GenPatientProfile
.venv/bin/jupyter lab generation/notebook_test_prompts.ipynb
```

Redémarrer le noyau après toute installation. `uv sync --locked` rétablit ensuite
la dépendance verrouillée. Le verrou du dépôt reste sur la version PyPI publiée.

Dans la cellule des paramètres, par exemple :

```python
EXPERIMENT_NAME = "essai_fiches_7984ba9"
CODE_CARDS_BUNDLE = REPO_ROOT / "data/profile_generation/fiches_codes_new/recode-icd_fiches_generation_7984ba9_atih-2025"
CODE_CARD_RESOLUTIONS = REPO_ROOT / "data/profile_generation/code_card_resolutions_7984ba9.json"
```

Conserver `REFERENTIALS` pour les autres référentiels Zenodo. Chaque expérience
archive les empreintes des nouvelles fiches et de l'export. Elle conserve aussi
`code_cards_resolutions` (réponse et motif par code), `code_cards_missing_codes`
et `code_cards_version` dans `baseline.parquet`. Les codes absents de l'export ne
sont pas remplacés par une catégorie : demander un export complété avec ces codes.
Les réponses négatives n'empêchent pas la génération du compte rendu ; elles
signalent l'absence de fiche utilisable et doivent être examinées avant l'appel API.

Les expériences existantes ne sont pas réécrites. Pour comparer seulement les
prompts, garder la même expérience et créer des variantes A/B. Un changement de
fiches ou de version GenPatientProfile nécessite une nouvelle expérience.

Pour le prochain dépôt Zenodo, livrer `code_card_resolutions.json` à la racine
commune des référentiels, avec `codes.csv` et les deux bibliothèques correspondant
exactement à l'export. Les autres référentiels nécessaires au pipeline doivent
également être conservés. Une publication PyPI ne met pas à jour Zenodo.
