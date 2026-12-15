# Carte d'intégration XENO / XPv4

Ce document est une carte de réutilisation, pas une fusion : chaque repo garde son rôle.
Les emplacements cités ont été vérifiés sur cette machine le 2026-12-15.

## Doublons constatés (à réutiliser, pas à réécrire)

| Brique | Implémentations existantes | Recommandation |
|---|---|---|
| Codec BF16 top-15 | `xeno-repos/xeno-prototypes/xeno.h` (`xeno_v7_find_top15`, encodeur AVX2), `xeno-repos/xeno-moe/zerocopy_moe.c`, `xeno-repos/xeno-unified4k`, `xeno-repos/xeno-osfs/xenofs_pack.c` | Garder `xeno-prototypes/xeno.h` comme référence C ; le Python de `xeno-jepa` suit désormais la même LUT triée. Toute nouvelle implémentation doit être comparée à cette référence. |
| Dot produit BF16 / exactitude | `xeno-repos/xeno-exact-numerics`, `xeno-repos/xpv4-*` | La projection native de `xeno-jepa` est volontairement minimale ; pour l'exactitude, brancher `xeno-exact-numerics` plutôt que d'écrire un second accumulateur. |
| Moteur XPv4 D=128 | `xeno-repos/xpv4-d128`, `xeno-repos/xpv4-kv-router`, `xeno-repos/xeno-moe`, et la copie vendored `xeno-jepa/core/xeno_xpv4_world.h` | La copie de `xeno-jepa` n'a pas d'upstream exact (hash vérifié). Si un moteur canonique est choisi, remplacer la copie par une dépendance épinglée. |
| Routage MoE | `xeno-repos/xpv4-moe-d128`, `xeno-repos/xeno-moe/zerocopy_moe.c` | `xpv4-moe-d128` est le banc de mesure ; il lui manque une CI (ajoutée sur cette branche locale). |

## Intégrations qui ont du sens

1. **xeno-jepa ← xeno-exact-numerics** : le prédicteur JEPA n'a pas besoin d'un second format BF16 ; l'accumulation exacte est déjà là.
2. **xeno-jepa ← xpv4-* (moteur monde)** : le world memory est un lookup XPv4 ; le brancher sur le kernel canonique évite la dérive de la copie locale.
3. **xpv4-moe-d128 → xeno-jepa** : le world model peut consommer les tops-M du routeur MoE comme transitions latentes (piste, non implémentée).
4. **xeno-lang** : le codec BF16 pourrait devenir un builtin de langage, mais aucun cas d'usage concret n'est défini aujourd'hui ; ne pas le faire pour l'instant.

## Intégrations à éviter

- **xeno-llamacpp** : c'est de l'inférence de poids GGUF (sidecar Q6/Q8) ; aucun rapport avec le prédicteur JEPA. Ne pas mélanger.
- **Fusion de repos** : les briques sont indépendamment testables ; la duplication actuelle est plus sûre qu'un monorepo sans tests.

## État des CI (vérifié via GitHub le 2026-12-15)

| Repo | CI |
|---|---|
| `xeno-lang` | verte, Pages opérationnel |
| `xeno` | runs en cours |
| `xeno-llamacpp` | verte |
| `xeno-jepa` | verte (extensions Windows à confirmer) |
| `xpv4-moe-d128` | **aucun workflow** - Actions activées, rien à exécuter |
