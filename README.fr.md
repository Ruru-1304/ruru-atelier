# Ruru Atelier

Utiliser le processeur graphique d'une PlayStation 4 depuis son PC : donner la vue à un modèle local, indexer des photos, agrandir des images, ou lancer ses propres programmes de calcul. [English](README.md)

Ruru Atelier est un [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm) modifié, l'application homebrew qui fait tourner Qwen3.5-9B sur la console. L'application garde sa discussion et son API, et ouvre une seconde porte : un programme du PC reçoit environ 1 Go de mémoire graphique, y place des poids et des programmes compilés, les lance et lit les résultats. Un nouveau moteur ne demande aucun nouveau paquet sur la console.

> **Une expérience, pour des personnes qui utilisent déjà des homebrews.** Le projet ne contient aucune faille et n'explique pas comment débrider une console. Une GeForce RTX 2060 fait le même travail 2 à 20 fois plus vite en consommant moins : on vient ici pour le matériel, pas pour la vitesse.

| Moteur | Ce qu'il fait | Mesuré sur une PS4 |
|---|---|---|
| **Vision** | L'encodeur d'images de Qwen3.5-9B, écrit pour la puce de la PS4. Questions sur des photos, documents, graphiques | 3 à 18 s par question ; 85 % sur 400 questions publiques |
| **Photos** | Vecteurs SigLIP 2 pour [ruru-photo-search](https://github.com/Ruru-1304/ruru-photo-search) | 0,87 s par photo |
| **Agrandissement** | Le petit réseau de Real-ESRGAN, ×4 | 0,4 s pour une vignette, 3 s pour 375 × 500 |

## État de cette version

Les chiffres de cette page ont été mesurés avec la version dont celle-ci est issue. Pour la publication, une partie inutilisée a été retirée (une route de transcription) et des messages ont été traduits. Cette version a ensuite tourné environ une heure sur une console (version système 14.00), comparée aux résultats précédents : 60 réponses sur 60 à propos d'images sont identiques, 100 vecteurs de photos sur 100 aussi, et une photo prend 0,87 s. Elle a été lancée par le réseau (`program`) ; son paquet s'installe, mais son lancement depuis l'écran d'accueil n'a pas encore été contrôlé.

## Ce qu'il faut

- Une PS4 qui fait tourner [GoldHEN](https://github.com/GoldHEN/GoldHEN) et [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm#requirements), sur le réseau local. Mesures faites en version système 14.00.
- Un PC Windows avec Git Bash, Python 3.10 ou plus récent, et les outils décrits par le README de Garlic, dans un même dossier : `zig/` (**0.14.1** ; la 0.15 ne convient pas), `OpenOrbis/` et `dotnet/`. Linux n'a pas été essayé.
- Environ 5 Go libres sur la console, et sur le PC 1 Go pour la vision ou 7 Go pour les photos.

## Installer

**1. Construire l'application.** Le script télécharge Garlic 1.23, applique les modifications, contrôle chaque téléchargement et compile.

```
git clone https://github.com/Ruru-1304/ruru-atelier
cd ruru-atelier
pip install -r requirements.txt
export GARLIC_TOOLCHAIN=C:/ps4/toolchain
bash console/build.sh
```

**2. L'installer.** Copier le `.pkg` de `build/garlic/build/chat/` sur la console et l'installer comme Garlic. « Ruru Atelier » est une application à part (PSAI00019) et ne remplace rien.

**3. Lui donner le modèle de langage.** Télécharger `qwen3.5-9b-q4s.bin` (4,3 Go) depuis [garlic-llm-ps4](https://huggingface.co/garlic-llm/garlic-llm-ps4) et le copier par FTP dans `/data/ruru/poids/` sur la console.

**4. Associer le PC et la console.** Démarrer le serveur FTP de GoldHEN, puis :

```
export ATELIER_HOST=192.0.2.10        # l'adresse de votre console
python -m ruru_atelier key            # crée atelier.key et la copie sur la console
```

Fermer l'application, la rouvrir, et vérifier :

```
python -m ruru_atelier status
```

## Utiliser

```
python -m ruru_atelier weights vision                 # une fois : télécharge 870 Mo et convertit
python -m ruru_atelier see facture.jpg "Quel est le total ?"

python -m ruru_atelier weights upscale
python -m ruru_atelier upscale petite.png grande.png

pip install ../ruru-photo-search                      # pour les photos
hf download google/siglip2-so400m-patch16-384 model.safetensors tokenizer.json --revision dd658faa --local-dir weights/siglip2
python -m ruru_atelier weights photos
python -m ruru_atelier index /photos --db photos.sqlite
```

La première utilisation d'un moteur copie ses poids sur la console. L'index se consulte ensuite sur le PC, sans la console, avec ruru-photo-search.

| Variable | Sens |
|---|---|
| `ATELIER_HOST` | l'adresse de la console |
| `GARLIC_TOOLCHAIN` | les outils de compilation, qui servent aussi aux programmes graphiques |
| `ATELIER_API_KEY` | la clé de l'API de Garlic, si vous en avez mis une dans l'application |
| `ATELIER_GARLIC`, `ATELIER_WEIGHTS`, `ATELIER_KEY` | d'autres emplacements pour les sources modifiées, les poids et la clé |

## Sécurité

**Pour un réseau domestique de confiance. N'ouvrez jamais ces ports sur Internet.**

- Le port 8081 ne répond qu'à la clé de 64 bits, mais la clé et les données **circulent en clair** : qui peut écouter le réseau peut la prendre.
- Qui possède la clé possède le processeur graphique, peut lire et écrire `/data/ruru` et lancer un programme qui s'y trouve. Un programme graphique n'est pas confiné : une erreur peut figer la console.
- Le port 8080 est l'API de Garlic. Cette application l'active d'elle-même, et elle est ouverte à tout le réseau tant qu'aucune clé n'est définie dans l'application (Réglages, API). Le serveur FTP de GoldHEN n'a pas de mot de passe : coupez-le quand il ne sert pas.
- `atelier.key` reste sur votre PC et figure dans `.gitignore`. Pour en changer, supprimez le fichier et relancez `key`.
- Les poids sont lus comme de simples tableaux : un fichier `.pth` qui contient autre chose est refusé.

## Écrire son moteur

[`upscale.py`](ruru_atelier/upscale.py) avec [`shaders/conv.cl`](console/atelier.patch) est le plus petit exemple complet. Les pièces :

- **`Atelier`** ([client.py](ruru_atelier/client.py)) : mémoire, zones nommées, envoi de commandes, fichiers de la console.
- **`Engine`** ([engine.py](ruru_atelier/engine.py)) : compile un fichier OpenCL de `shaders/`, garde un espace de travail et charge les poids une fois dans une zone scellée. Le processeur graphique contrôle la somme des poids avant et après chaque travail ; un bloc abîmé est rechargé seul.
- **Essais sans console** : `gcn_emu.py`, de Garlic, exécute sur le PC le programme compilé. Voir [test_kernels.py](tests/test_kernels.py).

Un envoi doit durer moins de 0,4 s environ : la console dessine son écran avec la même puce.

## Limites

- Vision : documents et manuscrits français 97 %, graphiques et schémas 80 %, infographies 77 %, distances et positions dans des scènes réelles 62 %. Quarante questions par famille : un écart de moins de dix points ne prouve rien. **Le modèle invente quand l'image n'a pas la réponse.**
- Le modèle de langage répond à une demande à la fois.
- Les verrous entre travaux ne valent que pour les programmes d'un même PC. Ne pilotez pas une console depuis deux PC.
- L'application a tourné une douzaine d'heures d'affilée, pas davantage. Le mode sans modèle de langage (`mode gpu`) n'a jamais été essayé sur console.
- Au-delà de 256 pixels, une image est agrandie par tuiles. Par rapport à un calcul en une fois, jusqu'à 0,2 % des valeurs diffèrent près des raccords, de 13/255 au plus ; dans une tuile, la console est à 1/255 près de la référence.
- Agrandir une image sert à l'œil : cela n'a aidé ni le modèle ni un OCR à lire.
- Certains noms de dossiers sur la console sont en français (`poids`).

## Tests

Application construite et `GARLIC_TOOLCHAIN` défini, sans console :

```
python tests/test_server.py       # Windows
python tests/test_kernels.py
```

Écrit avec l'aide d'un assistant d'IA (Claude).

## Licence

[GPLv3](LICENSE), comme Garlic LLM. Modèles et outils : [CREDITS.md](CREDITS.md). Sans lien avec Sony Interactive Entertainment.
