# TP3 — Mémoire, entrées multimodales et agent « chef personnel », avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Les TP précédents ont montré comment appeler un modèle (TP1) et lui donner des outils (TP2). Il reste trois obstacles avant d'obtenir un assistant réellement utilisable :

- **Il oublie tout.** Chaque appel est isolé : si vous dites votre prénom puis le redemandez, le modèle ne s'en souvient pas. Une conversation suivie demande une **mémoire**.
- **Il ne lit que du texte.** Les utilisateurs envoient aussi des photos et des messages vocaux. Il faut savoir construire des messages **multimodaux** et choisir le bon modèle pour chaque type d'entrée.
- **Il faut assembler les briques.** Un vrai assistant combine un rôle (system prompt), des outils et une mémoire. Ce TP se termine par un petit **chef personnel** qui propose des recettes à partir des restes de votre frigo.

Comme dans les TP précédents, tout s'exécute avec des modèles open source de Hugging Face, sur votre machine : gratuit et sans clé d'API payante. Pour la recherche web, on réutilise `ddgs` (DuckDuckGo). Les petits modèles ont des limites, que le TP rend visibles : mauvaise utilisation des outils (déjà vue au TP2), réponses approximatives sur les images, transcription imparfaite du son.

### Objectifs

À la fin du TP, vous saurez :

1. Expliquer pourquoi un agent « oublie » et comment un checkpointer, avec un identifiant de conversation (`thread_id`), lui donne une mémoire.
2. Observer et inspecter l'état d'une conversation mémorisée, et comprendre les limites de cette mémoire.
3. Construire un message LangChain composé de plusieurs blocs (texte, image, son) et expliquer l'encodage base64.
4. Interroger une image avec un petit modèle vision-langage local.
5. Transcrire un message vocal avec un modèle de reconnaissance de la parole, puis traiter la transcription avec un modèle de texte.
6. Assembler rôle, outil de recherche web et mémoire dans un agent « chef personnel », et gérer la taille de l'historique.

### Organisation du TP

| Partie | Thème |
|---|---|
| 0 | Préparation de l'environnement, du token et du modèle |
| 1 | La mémoire de conversation |
| 2 | Les messages multimodaux : texte, image, son |
| 3 | Le chef personnel : rôle, outil et mémoire |
| 4 | Bilan |

Chaque partie commence par un objectif, des définitions et une démarche. Elle se découpe ensuite en questions courtes. Chaque question comporte :

- une phrase qui explique ce qu'on cherche ;
- un bloc de code, souvent avec des `# TODO` à compléter, quand la question demande du code ;
- une **Indication**, qui vous met sur la voie sans donner la solution ;
- un **Résultat attendu**, qui vous permet de vérifier votre travail vous-même.

Les questions qui demandent une réponse écrite se traitent dans une cellule Markdown du notebook.

### Vocabulaire commun

| Terme | Définition simple |
|---|---|
| Mémoire (short-term memory) | Historique de la conversation conservé entre deux appels, pour une conversation donnée. |
| Checkpointer | Objet qui sauvegarde l'état d'un agent après chaque échange. |
| `thread_id` | Identifiant d'une conversation. Un même identifiant reprend la conversation, un autre en commence une nouvelle. |
| Modalité | Type d'entrée : texte, image, son. |
| Message multimodal | Message dont le contenu est une liste de blocs (texte, image, son). |
| Base64 | Façon de transformer un fichier binaire en texte, pour l'envoyer dans un message. |
| Encodeur d'image | Partie d'un modèle qui transforme les pixels d'une image en nombres (vecteurs) que le modèle de langage sait lire. |
| Modèle vision-langage (VLM) | Modèle qui reçoit une image et du texte, et répond en texte. |
| Reconnaissance de la parole (ASR) | Transcription d'un enregistrement audio en texte. |
| Fenêtre de contexte | Nombre maximal de tokens que le modèle peut lire en une fois. |

### Schéma d'ensemble

```
entrée utilisateur : texte, image ou son
---
conversion en texte si besoin (VLM pour l'image, ASR pour le son)
---
agent : system prompt + outils + historique (mémoire, par thread_id)
---
réponse
---
sauvegarde de l'historique de la conversation
```

### Modèles utilisés

- Texte : `Qwen/Qwen2.5-0.5B-Instruct` (le plus léger). Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct`.
- Image : `HuggingFaceTB/SmolVLM-256M-Instruct` (256 millions de paramètres, modèle vision-langage).
- Son : `openai/whisper-tiny` (39 millions de paramètres, reconnaissance de la parole).

Vérifiez sur le Hub que ces noms existent encore avant le TP.

---

## Partie 0 — Préparation

Cette partie réutilise la mise en place du TP1 et ajoute les bibliothèques pour l'image et le son.

**Définitions.**

- Token Hugging Face : clé personnelle qui prouve que vous avez un compte. Elle sert à télécharger les modèles.
- Pillow (`PIL`) : bibliothèque Python pour ouvrir et manipuler des images.
- `sounddevice` : bibliothèque pour enregistrer le son du microphone.

**Démarche.** Installer les paquets, écrire le token dans la première cellule, charger le modèle de texte.

### Q0.1 — Installer les bibliothèques

```
pip install langchain langchain-huggingface langgraph transformers torch accelerate pillow sounddevice soundfile ddgs pandas
```

Indication : utilisez le même environnement virtuel que pour les TP précédents. `langgraph` est normalement installé avec LangChain, mais le lister ne coûte rien.

Résultat attendu : `pip list` affiche `langgraph`, `pillow`, `sounddevice` et `ddgs`.

### Q0.2 — Renseigner le token

Écrivez votre token Hugging Face directement dans la première cellule du notebook. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : votre token Hugging Face
os.environ["HF_TOKEN"] = HF_TOKEN     # les bibliothèques HF lisent cette variable
```

Indication : c'est le même token que dans les TP précédents.

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Charger le modèle de texte

```python
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = HuggingFacePipeline.from_model_id(
    model_id=...,                 # TODO : utiliser MODEL_ID
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "return_full_text": False,
        "do_sample": False,       # réponses reproductibles
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(model)` affiche `ChatHuggingFace`.

---

## Partie 1 — La mémoire de conversation

**Objectif.** Constater qu'un agent seul n'a aucune mémoire, puis lui en donner une avec un checkpointer, et comprendre ce que cette mémoire contient et ses limites.

**Définitions.**

- Stateless (sans état) : chaque appel à l'agent est indépendant. L'agent ne garde rien de l'appel précédent.
- Checkpointer : objet passé à `create_agent`. Après chaque échange, il sauvegarde l'état de la conversation (la liste des messages) et le recharge au prochain appel.
- `InMemorySaver` : checkpointer qui garde les données dans la mémoire vive du programme. Il convient pour les tests et les notebooks, mais tout est perdu quand le programme s'arrête.
- `thread_id` : identifiant d'une conversation, passé dans la configuration de l'appel. Le checkpointer s'en sert comme clé pour retrouver l'historique. Un même `thread_id` reprend une conversation, un autre `thread_id` repart de zéro.
- Configuration (`config`) : dictionnaire passé en second argument de `invoke`, de la forme `{"configurable": {"thread_id": "1"}}`.

**Démarche.**

1. Observer un agent sans mémoire.
2. Ajouter un checkpointer et un `thread_id`.
3. Refaire la même conversation.
4. Tester un autre `thread_id`.
5. Inspecter l'état sauvegardé.
6. Discuter les limites.

### Q1.1 — Créer un agent sans mémoire

Importez `create_agent` et créez un agent avec votre modèle, sans system prompt ni outil.

```python
from langchain.agents import create_agent

agent = ...   # TODO : create_agent(model=model)
```

Indication : `model` est l'objet `ChatHuggingFace` de la Q0.3.

Résultat attendu : pas d'erreur.

### Q1.2 — Donner une information à l'agent

Envoyez le message « Hello my name is Seán and my favourite colour is green » et affichez la réponse complète avec `pprint`. Combien y a-t-il de messages dans la réponse ?

```python
from langchain.messages import HumanMessage
from pprint import pprint

question = HumanMessage(content="Hello my name is Seán and my favourite colour is green")

response = ...   # TODO : agent.invoke({"messages": [question]})
pprint(response)
print(len(response["messages"]))
```

Indication : `response["messages"]` est la liste des messages de la conversation.

Résultat attendu : 2 messages : votre `HumanMessage` et la réponse `AIMessage`.

### Q1.3 — Tester l'oubli

Posez maintenant la question « What's my favourite colour? » avec le même agent. Le modèle connaît-il la réponse ? Combien y a-t-il de messages dans la nouvelle réponse ?

```python
question = HumanMessage(content="What's my favourite colour?")

# TODO : invoquer l'agent, afficher la réponse complète avec pprint et le nombre de messages
```

Indication : l'agent ne reçoit que la liste de messages que vous lui passez dans cet appel.

Résultat attendu : le modèle ne connaît pas la couleur (il dit ne pas savoir ou invente). Il n'y a encore que 2 messages, car l'échange précédent n'a pas été conservé.

### Q1.4 — Ajouter un checkpointer

Recréez l'agent avec un checkpointer `InMemorySaver`. Un checkpointer s'ajoute avec l'argument `checkpointer` de `create_agent`.

```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=...,                      # TODO : la variable model
    checkpointer=...,               # TODO : une instance de InMemorySaver (avec parenthèses)
)
```

Indication : `InMemorySaver()` crée un objet. On passe cet objet, pas la classe.

Résultat attendu : pas d'erreur. L'agent est prêt, mais il faut encore lui dire de quelle conversation il s'agit.

### Q1.5 — Définir la conversation avec un `thread_id`

Créez la configuration qui identifie la conversation numéro 1.

```python
config = ...   # TODO : un dictionnaire {"configurable": {"thread_id": "1"}}
print(config)
```

Indication : le `thread_id` est une chaîne de caractères. Sans lui, le checkpointer ne sait pas quelle conversation sauvegarder.

Résultat attendu : le dictionnaire s'affiche.

### Q1.6 — Refaire la conversation avec mémoire

Envoyez les deux mêmes messages que dans les Q1.2 et Q1.3, en passant `config` à chaque appel. Le modèle retrouve-t-il la couleur ? Combien y a-t-il de messages après le deuxième appel ?

```python
first = HumanMessage(content="Hello my name is Seán and my favourite colour is green")
second = HumanMessage(content="What's my favourite colour?")

response = agent.invoke({"messages": [first]}, ...)    # TODO : ajouter config comme deuxième argument
# TODO : le second appel, avec config aussi
# TODO : afficher la réponse complète avec pprint et le nombre de messages
```

Indication : `agent.invoke(entrée, config)`. Vous n'envoyez que le nouveau message : l'historique est rechargé par le checkpointer.

Résultat attendu : 4 messages (deux questions, deux réponses), et une réponse qui mentionne le vert. Un petit modèle peut se tromper même avec l'historique : si c'est le cas, notez-le, et essayez avec `Qwen/Qwen2.5-1.5B-Instruct`.

### Q1.7 — Changer de conversation

Posez la question sur la couleur avec un autre `thread_id`, par exemple `"2"`. Que se passe-t-il ? Pourquoi ?

```python
config2 = ...   # TODO : configuration avec thread_id "2"
# TODO : invoquer l'agent avec la question « What's my favourite colour? » et config2
```

Indication : chaque `thread_id` a son propre historique.

Résultat attendu : le modèle ne connaît pas la couleur, comme dans la Q1.3. La conversation 2 est vide.

### Q1.8 — Inspecter l'état sauvegardé

Affichez les messages sauvegardés pour le thread 1, puis pour le thread 2, avec la méthode `get_state`.

```python
state = agent.get_state(config)
print(state.values["messages"])
# TODO : afficher le nombre de messages de chaque thread (config et config2)
```

Indication : `get_state(config)` renvoie un instantané (`StateSnapshot`) de la conversation. Sa propriété `values` est un dictionnaire dont la clé `messages` contient la liste des messages.

Résultat attendu : 4 messages pour le thread 1, 2 pour le thread 2 (la question posée et la réponse).

### Q1.9 — Les limites de cette mémoire

Répondez aux deux questions.

1. Que se passe-t-il pour l'historique si vous redémarrez le noyau du notebook, ou si vous recréez l'objet `InMemorySaver` ? Pourquoi ?
2. À chaque appel, l'historique complet est renvoyé au modèle. Quel problème cela pose-t-il quand la conversation devient longue avec un petit modèle ? (Revoyez la fenêtre de contexte, TP1, Partie 4.)

Indication : `InMemorySaver` garde tout dans la mémoire vive. Pour conserver des données entre deux exécutions, on utiliserait un checkpointer qui écrit dans une base de données.

Résultat attendu : (1) tout est perdu, car les données sont en mémoire vive ; (2) l'historique grossit à chaque tour jusqu'à dépasser la fenêtre de contexte, ce qui ralentit le modèle puis fait perdre le début de la conversation.

---

## Partie 2 — Les messages multimodaux : texte, image, son

**Objectif.** Comprendre comment un message peut contenir autre chose que du texte, et traiter localement une image et un enregistrement vocal.

**Définitions.**

- Modalité : type d'information (texte, image, son).
- Message multimodal : dans LangChain, le contenu d'un `HumanMessage` peut être une liste de blocs. Chaque bloc a un `type` : `text`, `image` ou `audio`.
- Base64 : encodage qui transforme des octets (un fichier image ou son) en un texte composé de lettres, chiffres et quelques signes. On peut ainsi mettre un fichier dans un message texte. Le texte obtenu est environ un tiers plus long que le fichier.
- Type MIME (`mime_type`) : étiquette qui indique la nature d'un fichier, par exemple `image/png` ou `audio/wav`.
- Encodeur d'image : un modèle de texte lit des tokens, c'est-à-dire des morceaux de mots transformés en listes de nombres (des vecteurs). Une image, elle, est une grille de pixels. L'encodeur d'image est la partie qui découpe l'image en petits carrés et transforme chacun en vecteur, du même genre que ceux du texte. Le modèle de langage peut alors « lire » l'image comme une suite de tokens spéciaux.
- Modèle vision-langage (VLM) : modèle qui possède un encodeur d'image en plus du modèle de langage. Un modèle de texte comme Qwen n'en a pas.
- Reconnaissance de la parole (ASR) : transforme un enregistrement audio en texte. Whisper est un modèle de ce type.

**Démarche.**

1. Construire un message à plusieurs blocs et regarder sa structure.
2. Encoder une image en base64 et construire le message correspondant.
3. Poser une question sur l'image avec un modèle vision-langage local.
4. Enregistrer un son, le transcrire, puis traiter la transcription avec le modèle de texte.
5. Comparer les trois modalités.

### Q2.1 — Construire un message avec des blocs

Construisez un message dont le contenu est une liste contenant un seul bloc de texte : « What is the capital of The Moon? ». Affichez le type du contenu et le contenu.

```python
question = HumanMessage(content=[
    {"type": "text", "text": ...},    # TODO : la question
])
print(type(question.content))
pprint(question.content)
```

Indication : un bloc de texte est un dictionnaire avec deux clés : `type` (valeur `"text"`) et `text`.

Résultat attendu : le type du contenu est `list`. La liste contient un dictionnaire.

### Q2.2 — Envoyer ce message au modèle de texte

Créez un agent avec le system prompt « You are a science fiction writer, create a capital city at the users request. » et envoyez-lui le message de la Q2.1.

```python
scifi_agent = create_agent(
    model=model,
    system_prompt="You are a science fiction writer, create a capital city at the users request.",
)

response = scifi_agent.invoke(...)    # TODO : voir l'indication
print(response["messages"][-1].content)
```

Indication, en trois étapes :

1. Un agent s'invoque avec un dictionnaire qui n'a qu'une clé, `"messages"`. Sa valeur est une liste de messages. C'est la même structure que dans la Partie 1 (Q1.2) : `agent.invoke({"messages": [question]})`.
2. Le message à envoyer est la variable `question` créée à la Q2.1.
3. Il suffit donc de remplacer les `...` par `{"messages": [question]}`.

Si une erreur s'affiche (le modèle local n'accepte pas toujours une liste de blocs de texte), lisez sa dernière ligne, puis remplacez le contenu par une simple chaîne de caractères : `HumanMessage(content="What is the capital of The Moon?")`.

Résultat attendu : une réponse sur la capitale de la Lune, ou une erreur liée au format du contenu.

### Q2.3 — Charger une image

Choisissez une image (PNG ou JPG) sur votre machine, par exemple une photo d'une ville, et chargez-la avec Pillow.

```python
from PIL import Image

image_path = "capital.png"    # TODO : chemin de votre image
image = Image.open(image_path).convert("RGB")
print(image.size)
# TODO : afficher l'image dans le notebook en écrivant simplement `image` dans la dernière ligne de la cellule
```

Indication : `image.size` est un couple (largeur, hauteur) en pixels. Dans un notebook, écrire un objet `PIL` seul dans la dernière ligne d'une cellule l'affiche.

Résultat attendu : la taille de l'image, puis l'image affichée.

### Q2.4 — Encoder l'image en base64

Lisez les octets du fichier, encodez-les en base64 et mesurez les longueurs avant et après.

```python
import base64

with open(image_path, "rb") as f:        # "rb" : lecture en mode binaire
    img_bytes = f.read()

img_b64 = ...    # TODO : base64.b64encode(img_bytes).decode("utf-8")
print(len(img_bytes), len(img_b64))
print(img_b64[:60])
```

Indication : `b64encode` renvoie des octets. `.decode("utf-8")` les convertit en chaîne de caractères.

Résultat attendu : `len(img_b64)` vaut environ 4/3 de `len(img_bytes)`. Le début de la chaîne est une suite de lettres et de chiffres.

### Q2.5 — Construire le message image de LangChain

Construisez un message qui contient une question texte et l'image encodée.

```python
multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Tell me about this capital"},
    {"type": "image", "base64": ..., "mime_type": "image/png"},   # TODO : img_b64
])

# Affichez seulement les types des blocs, pas le contenu (trop long)
print([block["type"] for block in multimodal_question.content])
```

Indication : adaptez `mime_type` à votre fichier (`image/jpeg` pour un JPG).

Résultat attendu : `['text', 'image']`.

### Q2.6 — Pourquoi le modèle de texte ne suffit pas

Envoyez ce message à votre agent de texte. Que se passe-t-il ? Pourquoi un modèle comme Qwen 0.5B ne peut-il pas « voir » l'image ?

```python
response = ...   # TODO : invoquer scifi_agent avec multimodal_question (même structure qu'à la Q2.2)
print(response["messages"][-1].content)
```

Indication : relisez la définition de l'encodeur d'image dans cette partie. Qwen 0.5B reçoit seulement du texte transformé en tokens. Il n'a pas la partie qui transforme les pixels en vecteurs, donc une image n'a pas de sens pour lui. Si une erreur s'affiche, lisez sa dernière ligne.

Résultat attendu : soit une erreur, soit une réponse qui ignore l'image ou invente. Dans tous les cas, le modèle n'a pas vu l'image.

### Q2.7 — Charger un modèle vision-langage

Chargez le petit modèle vision-langage de Hugging Face avec la fonction `pipeline` de `transformers`.

```python
from transformers import pipeline

vlm = pipeline(
    "image-text-to-text",                        # tâche : image + texte vers texte
    model=...,                                   # TODO : "HuggingFaceTB/SmolVLM-256M-Instruct"
)
```

Indication : le premier chargement télécharge le modèle, comme au TP1.

Résultat attendu : pas d'erreur. `type(vlm)` affiche un pipeline `ImageTextToTextPipeline`.

### Q2.8 — Interroger l'image

Posez la question « Describe this image. » avec le pipeline. Avec les versions récentes de `transformers`, l'image se place **dans le contenu du message**, dans un bloc de type `image`, et non dans un argument séparé : le pipeline refuse un argument `images` à côté du message.

```python
vlm_messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": ...},                       # TODO : le chemin de l'image (image_path)
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

outputs = vlm(
    text=vlm_messages,
    max_new_tokens=100,
    return_full_text=False,    # ne pas répéter la question dans la sortie
)
print(outputs[0]["generated_text"])
```

Indication : la clé `"url"` accepte une adresse web ou le chemin d'un fichier local. Si votre version refuse la clé `"url"` pour un fichier local, essayez `"path"`, ou la clé `"image"` avec l'objet `PIL` (`image`). Le message d'erreur indique la clé attendue.

Résultat attendu : une description de l'image, en anglais, de qualité variable.

### Q2.9 — Évaluer le modèle sur l'image

Posez 3 autres questions sur la même image, mesurez le temps de chaque réponse, puis jugez la qualité (exactitude, hallucinations). Comparez le format du pipeline avec celui du message LangChain de la Q2.5.

```python
import time

def ask_image(text):
    """
    Pose une question sur l'image au modèle vision-langage.

    Args:
        text: str, question en anglais

    Returns:
        str, réponse du modèle
    """
    messages = [...]    # TODO : même structure qu'à la Q2.8, avec text à la place de la question
    outputs = vlm(text=messages, max_new_tokens=100, return_full_text=False)
    return outputs[0]["generated_text"]

questions = [
    "How many people are in this image?",
    "What is the main colour?",
    "...",                       # TODO : une question de votre choix
]
for q in questions:
    # TODO : mesurer le temps avec time.perf_counter(), appeler ask_image(q) et afficher la réponse
    ...
```

Indication : `time.perf_counter()` avant et après l'appel, comme au TP1. Réutilisez la liste `vlm_messages` de la Q2.8 en remplaçant seulement le texte de la question.

Résultat attendu : trois réponses, leurs temps, et un commentaire : un modèle de 256 millions de paramètres décrit bien les scènes simples, mais se trompe sur les détails. Dans LangChain, l'image est dans le message sous forme de base64. Dans le pipeline Hugging Face, le bloc image contient un chemin ou une adresse.

### Q2.10 — Enregistrer un son

Enregistrez 5 secondes de voix avec le microphone, à 16 000 échantillons par seconde (la fréquence attendue par Whisper). Dites une phrase en anglais, par exemple « Hello, tell me about the capital of Morocco. ».

```python
import sounddevice as sd

duration = 5            # secondes
sample_rate = 16000     # échantillons par seconde

print("Recording...")
audio = sd.rec(
    int(duration * sample_rate),
    samplerate=sample_rate,
    channels=1,
    dtype="float32",
)
sd.wait()               # attendre la fin de l'enregistrement
print("Done.")

audio = audio.squeeze()   # (n, 1) devient (n,)
print(audio.shape, audio.dtype)
```

Indication : si vous n'avez pas de microphone, chargez un fichier avec `import soundfile as sf` puis `audio, sample_rate = sf.read("audio.wav")`. Le fichier doit être mono.

Résultat attendu : `audio.shape` vaut `(80000,)` (5 secondes × 16 000), de type `float32`.

### Q2.11 — Charger le modèle de reconnaissance de la parole

```python
asr = pipeline(
    "automatic-speech-recognition",
    model=...,                   # TODO : "openai/whisper-tiny"
)
```

Indication : même fonction `pipeline` que pour le VLM, avec une autre tâche.

Résultat attendu : pas d'erreur. `asr` est un pipeline de reconnaissance de la parole.

### Q2.12 — Comprendre l'entrée du pipeline

Le pipeline `asr` se lance avec un dictionnaire de la forme `{"raw": ..., "sampling_rate": ...}`. Répondez aux questions suivantes.

1. Que doit contenir la clé `"raw"` : un chemin de fichier, du texte, ou un tableau de valeurs ? Quelle variable de votre notebook correspond ?
2. Que représente `"sampling_rate"`, et quelle variable de votre notebook donne sa valeur ?
3. Pourquoi Whisper a-t-il besoin de connaître cette valeur ?

```python
help(asr)          # TODO : lire la documentation et chercher les mots « raw » et « sampling_rate »
print(type(audio), audio.shape, sample_rate)
```

Indication : `help(asr)` affiche l'aide de l'objet, et `help(asr.__call__)` celle de son appel. Cherchez aussi « sampling_rate » dans la documentation du pipeline sur le site de Hugging Face. Un enregistrement est une suite de mesures de la pression de l'air : `raw` est cette suite de mesures, `sampling_rate` est le nombre de mesures prises par seconde.

Résultat attendu : (1) `raw` est un tableau de valeurs décimales : la variable `audio` ; (2) `sampling_rate` est le nombre d'échantillons par seconde : la variable `sample_rate` ; (3) sans cette valeur, le modèle ne sait pas à quelle vitesse les mesures ont été prises, donc il ne peut pas interpréter la durée et la hauteur des sons.

### Q2.13 — Transcrire le son

Transcrivez votre enregistrement avec `asr`, en remplissant le dictionnaire d'après vos réponses de la Q2.12.

```python
result = asr({"raw": ..., "sampling_rate": ...})    # TODO : les deux variables de la Q2.12
print(result["text"])
```

Indication : `result` est un dictionnaire. Le texte transcrit est dans la clé `"text"`.

Résultat attendu : le texte de votre phrase, avec parfois des erreurs. Whisper-tiny est le plus petit des modèles Whisper : il se trompe sur les noms propres et les accents.

### Q2.14 — Traiter la transcription avec le modèle de texte

Envoyez le texte transcrit à votre modèle de texte, avec la consigne « Tell me about this audio file, which says: ... ».

```python
text_from_audio = ...        # TODO : result["text"]

response = ...               # TODO : model.invoke(...) avec un HumanMessage contenant la consigne et la transcription
print(response.content)
```

Indication : construisez la consigne avec une f-string : `f"... {text_from_audio}"`. `model.invoke` accepte une liste contenant un `HumanMessage`.

Résultat attendu : une réponse qui s'appuie sur le contenu de la transcription.

### Q2.15 — Comparer les trois modalités

Complétez un tableau qui résume ce que vous avez fait : pour chaque modalité, le modèle utilisé, la façon dont l'entrée arrive au modèle et une limite observée. Expliquez aussi la différence entre votre chaîne pour le son (ASR puis modèle de texte) et un modèle audio natif, qui reçoit directement le son (voir le notebook d'origine avec `gpt-audio`).

Indication : un modèle audio natif entend aussi le ton, le bruit de fond et la musique, alors que votre chaîne ne garde que les mots.

Résultat attendu : un tableau de 3 lignes (texte, image, son) et une explication de 2 à 3 phrases.

---

## Partie 3 — Le chef personnel : rôle, outil et mémoire

**Objectif.** Assembler un agent qui propose des recettes à partir des ingrédients restants, cherche sur le web et se souvient de la conversation.

**Définitions.**

- System prompt du chef : consigne qui donne le rôle (« personal chef »), la tâche (proposer des recettes avec les ingrédients donnés) et l'usage de l'outil (chercher des recettes sur le web).
- Outil `web_search` : fonction qui interroge DuckDuckGo avec `ddgs`, comme au TP2.
- Historique par conversation : dictionnaire qui associe un `thread_id` à la liste des messages de cette conversation. C'est la version écrite à la main de ce que fait un checkpointer.
- Troncature de l'historique : ne garder que les derniers messages, pour rester dans la fenêtre de contexte.

**Rappel (TP2).** Avec un modèle local, `create_agent(tools=[...])` n'appelle aucun outil : `tool_calls` reste vide. Le TP2 a montré une boucle d'agent écrite à la main, qui fonctionne. On la reprend ici en y ajoutant la mémoire.

**Démarche.**

1. Définir l'outil de recherche et le system prompt.
2. Essayer l'agent LangChain complet (outil + mémoire) et constater ce qui marche et ce qui ne marche pas.
3. Reprendre la boucle manuelle du TP2, avec un historique par conversation.
4. Tester une conversation en plusieurs tours, et une seconde conversation indépendante.
5. Limiter la taille de l'historique.

### Q3.1 — L'outil de recherche web

Définissez l'outil `web_search`, comme au TP2 (Q3.3).

```python
from langchain.tools import tool
from ddgs import DDGS

@tool
def web_search(query: str) -> str:
    """..."""                              # TODO : description de l'outil, en anglais
    results = ...                          # TODO : DDGS().text(query, max_results=3)
    lines = [f"- {r['title']}: {r['body'][:300]}" for r in results]
    return "\n".join(lines)

print(web_search.invoke("chicken and rice recipe"))
```

Indication : reprenez votre code du TP2.

Résultat attendu : quelques lignes de texte avec des titres et des extraits de recettes.

### Q3.2 — Le system prompt du chef

Écrivez le system prompt du chef. Il doit contenir : le rôle (« personal chef »), l'entrée (la liste d'ingrédients que l'utilisateur a chez lui), la tâche (chercher des recettes avec l'outil de recherche web), et la sortie (proposer des idées de recettes et donner les instructions si l'utilisateur le demande).

```python
chef_prompt = """
You are a personal chef. The user will give you a list of ingredients they have left over in their house.

...   # TODO : demander d'utiliser l'outil de recherche web pour trouver des recettes

...   # TODO : demander de proposer des recettes, et de donner les instructions si l'utilisateur les demande
"""
```

Indication : écrivez en anglais, en phrases courtes. Un petit modèle suit mieux des consignes brèves.

Résultat attendu : une chaîne de caractères de 3 à 4 phrases.

### Q3.3 — Essayer l'agent LangChain complet

Créez l'agent avec les trois ingrédients : le modèle, l'outil, le system prompt, et un checkpointer. Posez la question « I have some leftover chicken and rice. What can I make? » avec un `thread_id`. Affichez la réponse, les messages et les `tool_calls`.

```python
chef_agent = create_agent(
    model=model,
    tools=[...],                        # TODO : la liste des outils
    system_prompt=...,                  # TODO : chef_prompt
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "chef-1"}}

response = ...    # TODO : invoquer chef_agent avec la question et config
print(response["messages"][-1].content)
pprint(response["messages"])
print(response["messages"][-1].tool_calls)
```

Indication : même structure que dans la Partie 1 et que dans le TP2 (Q4.1) : `chef_agent.invoke({"messages": [HumanMessage(content="...")]}, config)`.

Résultat attendu : une réponse avec des idées de recettes, mais `tool_calls` est vide : le modèle n'a pas cherché sur le web et a répondu avec ses connaissances.

### Q3.4 — Analyser

Qu'est-ce qui fonctionne dans cet agent (rôle, mémoire) et qu'est-ce qui ne fonctionne pas (outil) ? Pourquoi ? Posez une seconde question dans la même conversation pour tester la mémoire, par exemple « Give me the instructions for the first recipe. ».

```python
# TODO : invoquer chef_agent avec la question de suivi et la même config, afficher la réponse
```

Indication : relisez la « Limite connue » du TP2, Partie 4.

Résultat attendu : le rôle et la mémoire fonctionnent (la réponse fait référence à la recette précédente). L'outil ne fonctionne pas avec un pipeline local, car LangChain ne transmet pas les outils au modèle.

### Q3.5 — Récupérer les fonctions du TP2

La boucle manuelle a besoin de deux fonctions écrites au TP2, `parse_tool_call` et `run_tool`. Recopiez-les telles quelles dans votre notebook.

```python
import json
import re
from langchain.messages import SystemMessage, HumanMessage, AIMessage

TOOLS = {"web_search": web_search}

def parse_tool_call(text):
    """
    Cherche une demande d'outil dans le texte écrit par le modèle.

    Args:
        text: str, réponse du modèle

    Returns:
        dict de la forme {"tool": str, "args": dict}, ou None si aucune demande valide
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and "tool" in data and "args" in data:
        return data
    return None

def run_tool(call):
    """
    Exécute l'outil demandé par le modèle.

    Args:
        call: dict {"tool": str, "args": dict}

    Returns:
        str, résultat de l'outil ou message d'erreur
    """
    name = call["tool"]
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'"
    try:
        return str(TOOLS[name].invoke(call["args"]))
    except Exception as e:
        return f"Error: {e}"
```

Indication : si vous avez gardé votre version du TP2, elle convient aussi.

Résultat attendu : `parse_tool_call('{"tool": "web_search", "args": {"query": "rice"}}')` renvoie le dictionnaire.

### Q3.6 — Le system prompt avec le format d'outil

Complétez le system prompt du chef avec la description de l'outil et la règle de format JSON, comme au TP2 (Q5.1 et Q5.2).

```python
tools_description = "\n".join(
    f"- {t.name}: {t.description} Arguments: {t.args}" for t in TOOLS.values()
)

chef_system_prompt = f"""
{chef_prompt}

You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.

Example:
User: I have some eggs and spinach.
Assistant: {{"tool": "web_search", "args": {{"query": ...}}}}
"""
```

Indication : remplacez `...` dans l'exemple par une requête de recherche pertinente, en anglais. Les doubles accolades produisent des accolades littérales dans une f-string.

Résultat attendu : `print(chef_system_prompt)` affiche le rôle, l'outil, la règle de format et un exemple.

### Q3.7 — L'historique par conversation

Créez le dictionnaire `conversations` et la fonction `chef(user_message, thread_id)`. À chaque appel, elle : retrouve (ou crée) la liste de messages de la conversation, y ajoute le message de l'utilisateur, lance la boucle d'agent du TP2, et garde les échanges dans l'historique.

```python
conversations = {}     # thread_id -> liste de messages

def chef(user_message, thread_id, max_steps=3):
    """
    Agent chef avec mémoire par conversation.

    Args:
        user_message: str, message de l'utilisateur
        thread_id: str, identifiant de la conversation
        max_steps: int, nombre maximal de tours de la boucle d'outils

    Returns:
        str, réponse finale
    """
    if thread_id not in conversations:
        conversations[thread_id] = [SystemMessage(content=chef_system_prompt)]
    messages = conversations[thread_id]            # même liste que dans le dictionnaire
    # TODO : ajouter HumanMessage(content=user_message) à messages
    for step in range(max_steps):
        text = model.invoke(messages).content
        print(f"[tour {step}] modèle : {text}")
        call = parse_tool_call(text)
        messages.append(AIMessage(content=text))
        if call is None:
            return text
        result = run_tool(call)
        print(f"[tour {step}] outil {call['tool']} : {result}")
        # TODO : ajouter à messages un HumanMessage qui contient le résultat de l'outil
        #        et demande de répondre à la question avec ce résultat
        ...
    return "Stopped: max_steps reached"
```

Question : pourquoi les modifications faites sur `messages` se retrouvent-elles dans `conversations[thread_id]` ?

Indication : `messages = conversations[thread_id]` ne copie pas la liste, il donne un second nom à la même liste. `messages.append(...)` la modifie en place. Pour le résultat de l'outil, écrivez par exemple `HumanMessage(content=f"Tool result: {result}. Now answer the user's question.")`.

Résultat attendu : la fonction s'exécute. Le dictionnaire grossit à chaque appel.

### Q3.8 — Premier tour

Posez la question « I have some leftover chicken and rice. What can I make? » dans la conversation `"chef-1"`.

```python
answer = chef("I have some leftover chicken and rice. What can I make?", "chef-1")
print(answer)
```

Indication : suivez les messages « [tour ...] » pour voir si le modèle demande l'outil.

Résultat attendu : le modèle demande `web_search`, l'outil renvoie des extraits de recettes, et la réponse finale propose des idées inspirées de ces extraits. Si le modèle se trompe de format, notez-le (c'est le comportement vu au TP2).

### Q3.9 — Deuxième tour dans la même conversation

Demandez les instructions de la première recette, sans répéter les ingrédients.

```python
answer = ...    # TODO : appeler chef avec « Give me the instructions for the first recipe. » et "chef-1"
print(answer)
```

Indication : le modèle ne peut répondre que s'il retrouve ses propositions précédentes dans l'historique. Appelez `chef(message, thread_id)` comme à la Q3.8.

Résultat attendu : une réponse qui détaille une des recettes proposées au tour précédent.

### Q3.10 — Une autre conversation

Posez la même question de suivi dans une nouvelle conversation `"chef-2"`.

```python
answer = ...    # TODO : appeler chef avec la même question et "chef-2"
print(answer)
```

Indication : la conversation `"chef-2"` n'a pas d'historique.

Résultat attendu : le chef ne sait pas de quelle recette on parle. Même constat qu'à la Q1.7.

### Q3.11 — Inspecter l'historique

Affichez, pour la conversation `"chef-1"`, le type de chaque message et ses 80 premiers caractères.

```python
for m in conversations["chef-1"]:
    # TODO : afficher type(m).__name__ et les 80 premiers caractères de m.content
    ...
```

Indication : `type(m).__name__` donne le nom de la classe du message. `m.content[:80]` garde 80 caractères.

Résultat attendu : une suite de messages `SystemMessage`, `HumanMessage` et `AIMessage`. Les résultats de l'outil apparaissent comme des `HumanMessage` qui commencent par « Tool result: ».

### Q3.12 — Limiter la taille de l'historique

Les extraits de recherche s'accumulent dans l'historique et remplissent vite la fenêtre de contexte. Écrivez `trim_history(messages, keep=8)` qui garde le system prompt et les `keep` derniers messages. Appelez-la avant chaque appel au modèle.

```python
def trim_history(messages, keep=8):
    """
    Garde le system prompt et les derniers messages.

    Args:
        messages: list de messages, le premier est le SystemMessage
        keep: int, nombre de derniers messages à garder

    Returns:
        list de messages raccourcie
    """
    # TODO : renvoyer [messages[0]] + les keep derniers messages
    ...

# Dans chef : remplacer model.invoke(messages) par model.invoke(trim_history(messages))
```

Question : quel inconvénient a cette troncature pour la mémoire ? Citez une information que le chef risque d'oublier.

Indication : une liste Python se coupe avec `messages[-keep:]`. Le system prompt est `messages[0]` : il faut donc couper `messages[1:]`.

Résultat attendu : `trim_history` renvoie au plus `keep + 1` messages, system prompt compris. Inconvénient : les informations du début de la conversation (par exemple la liste initiale d'ingrédients) disparaissent et le chef peut les oublier.

---

## Partie 4 — Bilan

**Objectif.** Faire le point sur ce qui marche avec les modèles locaux de ce TP, et sur ce qu'il reste à améliorer.

### Q4.1 — Tableau récapitulatif

Complétez le tableau suivant, d'après vos observations dans ce TP.

| Fonction | Résultat avec les modèles locaux de ce TP |
|---|---|
| Mémoire (checkpointer, `thread_id`) | ... |
| Appel d'outil avec `create_agent` | ... |
| Entrée image | ... |
| Entrée son | ... |

Indication : pour chaque ligne, dites si cela fonctionne, avec quel modèle, et quelle limite vous avez observée.

Résultat attendu : mémoire : fonctionne, car elle ne dépend pas du modèle ; outils avec `create_agent` : ne fonctionnent pas avec le pipeline local, d'où la boucle manuelle ; image : possible avec le petit VLM, de qualité limitée ; son : chaîne ASR puis modèle de texte, avec des erreurs de transcription.

### Q4.2 — Conclure

Résumez ce que vous avez appris sur la mémoire, les messages multimodaux et l'assemblage d'un agent. Proposez une amélioration pour le chef personnel (par exemple : accepter une photo du frigo, avec le VLM ; ou garder la conversation après redémarrage).

Indication : citez au moins un problème rencontré avec les petits modèles.

Résultat attendu : une conclusion écrite d'une dizaine de lignes.

---

## Pour aller plus loin

- Remplacer `InMemorySaver` par un checkpointer qui écrit dans une base de données (par exemple SQLite), pour conserver la conversation après un redémarrage.
- Brancher le chef sur le VLM : l'utilisateur envoie une photo de son frigo, le VLM liste les ingrédients, puis le chef cherche des recettes.
- Remplacer `whisper-tiny` par un Whisper plus grand (`whisper-base`, `whisper-small`) et comparer la qualité de la transcription et la vitesse.
- Utiliser un modèle accessible par API, qui gère nativement les outils, les images et le son, et comparer avec vos solutions locales.

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `InMemorySaver()` | Checkpointer qui garde l'historique en mémoire vive. | `InMemorySaver()` |
| `create_agent(..., checkpointer=...)` | Crée un agent qui sauvegarde son état après chaque échange. | `create_agent(model=model, checkpointer=InMemorySaver())` |
| `config` avec `thread_id` | Identifie la conversation à reprendre ou à créer. | `{"configurable": {"thread_id": "1"}}` |
| `agent.invoke(entrée, config)` | Lance l'agent pour la conversation désignée par `config`. | `agent.invoke({"messages": [m]}, config)` |
| `agent.get_state(config)` | Renvoie l'état sauvegardé d'une conversation. | `agent.get_state(config).values["messages"]` |
| `HumanMessage(content=[...])` | Message dont le contenu est une liste de blocs. | `HumanMessage(content=[{"type": "text", "text": "Hi"}])` |
| Bloc image LangChain | Bloc contenant une image encodée en base64. | `{"type": "image", "base64": b64, "mime_type": "image/png"}` |
| Bloc audio LangChain | Bloc contenant un son encodé en base64. | `{"type": "audio", "base64": b64, "mime_type": "audio/wav"}` |
| `base64.b64encode(octets)` | Encode des octets en base64. | `base64.b64encode(data).decode("utf-8")` |
| `Image.open(chemin)` | Ouvre une image avec Pillow. | `Image.open("capital.png").convert("RGB")` |
| `pipeline("image-text-to-text", model=...)` | Pipeline vision-langage de Hugging Face. L'image se place dans le contenu du message. | `vlm(text=messages, max_new_tokens=100)` |
| `pipeline("automatic-speech-recognition", model=...)` | Pipeline de reconnaissance de la parole. | `asr({"raw": audio, "sampling_rate": 16000})` |
| `help(objet)` | Affiche la documentation d'un objet Python. | `help(asr)` |
| `sd.rec(...)`, `sd.wait()` | Enregistrent le son du microphone, puis attendent la fin. | `sd.rec(80000, samplerate=16000, channels=1)` |
| `type(m).__name__` | Nom de la classe d'un objet. | `type(message).__name__` |

---

