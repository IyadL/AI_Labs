# TP1 — Modèles de langage, agents et prompting avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Les modèles de langage (LLM) sont aujourd'hui la brique de base de nombreuses applications : assistants conversationnels, aide à la rédaction, recherche d'information, extraction de données, agents qui utilisent des outils. Pour construire ce genre d'application, il ne suffit pas de « discuter avec un chatbot ». Il faut savoir appeler un modèle depuis un programme, contrôler sa façon de répondre et récupérer sa réponse dans une forme exploitable par le code.

Ce TP vous fait faire ces premiers pas avec **LangChain**. C'est une bibliothèque Python qui fournit une interface commune pour utiliser des modèles de fournisseurs différents. Les modèles viennent de **Hugging Face**, la plateforme qui héberge des milliers de modèles open source. Vous les exécuterez **sur votre propre machine**. Ce choix a trois avantages :

- C'est gratuit : aucune carte bancaire, aucun crédit à acheter.
- Vos données restent chez vous, car rien n'est envoyé à un service externe.
- Vous voyez ce qui se passe réellement : téléchargement, chargement en mémoire, génération, temps de calcul, paramètres de génération.

Le revers est qu'un petit modèle (0,5 milliard de paramètres) est moins précis qu'un gros modèle commercial. Il se trompe, invente, ignore parfois les consignes. C'est volontaire : ces défauts rendent visibles les limites des LLM et la raison d'être des techniques étudiées (system prompt, exemples, sortie structurée).

### Objectifs

À la fin du TP, vous saurez :

1. Choisir un modèle sur le Hub et le charger en local.
2. Distinguer le modèle brut (`llm`, texte vers texte) du modèle de chat (`model`, messages vers `AIMessage`).
3. Régler la génération : température, tirage aléatoire (`do_sample`), longueur maximale.
4. Créer un agent, lui envoyer des messages et lire sa réponse.
5. Gérer l'historique d'une conversation et comprendre pourquoi un LLM n'a pas de mémoire propre.
6. Afficher une réponse en streaming.
7. Guider le modèle avec un system prompt, des exemples (few-shot) et un format imposé.
8. Obtenir une réponse sous forme d'objet Python typé avec Pydantic, et gérer les cas où le modèle se trompe de format.

### Organisation du TP

Le TP suit une progression : du modèle seul à l'application complète.

| Partie | Thème |
|---|---|
| 0 | Préparation de l'environnement et du token |
| 1 | Initialiser et invoquer un modèle (`llm` et `model`) |
| 2 | Personnaliser la génération |
| 3 | Créer et invoquer un agent |
| 4 | Gérer l'historique de conversation |
| 5 | Streaming |
| 6 | System prompt |
| 7 | Few-shot prompting |
| 8 | Prompts structurés |
| 9 | Sortie structurée avec Pydantic |
| 10 | Mini-projet de synthèse |

Chaque partie commence par un objectif, des définitions et une démarche. Elle se découpe ensuite en questions courtes. Chaque question comporte :

- une phrase qui explique ce qu'on cherche ;
- un bloc de code, souvent avec des `# TODO` à compléter, quand la question demande du code ;
- une **Indication**, qui vous met sur la voie sans donner la solution ;
- un **Résultat attendu**, qui vous permet de vérifier votre travail vous-même.

Les questions qui demandent une réponse écrite se traitent dans une cellule Markdown du notebook.

### Vocabulaire commun

| Terme | Définition simple |
|---|---|
| LLM (Large Language Model) | Programme qui prédit le texte le plus probable après un texte donné. |
| Token | Morceau de mot (syllabe, mot court). Le modèle lit et écrit en tokens. |
| Paramètres (0.5B) | Nombres appris pendant l'entraînement. 0.5B = 500 millions. Plus il y en a, plus le modèle est puissant et lourd. |
| Prompt | Texte envoyé au modèle. |
| Wrapper | Classe qui entoure un autre objet pour lui donner une interface plus simple ou standard. |
| Hugging Face (HF) | Site et bibliothèque qui hébergent des milliers de modèles open source. |

### Schéma d'ensemble

```
Hugging Face Hub (modèle)
---
téléchargement (une seule fois) sur votre disque
---
llm = HuggingFacePipeline   (texte -> texte)
---
model = ChatHuggingFace(llm)   (messages -> AIMessage)
---
create_agent   (system prompt, historique, sortie structurée)
---
réponse : texte, flux de tokens ou objet Pydantic
```

### Modèles utilisés

- Modèle principal, utilisé dans tout le TP : `Qwen/Qwen2.5-0.5B-Instruct` (le plus léger).
- Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct` (il suffit de changer `MODEL_ID`).

Vérifiez sur le Hub que ces noms existent encore avant le TP.

---

## Partie 0 — Préparation de l'environnement

Un notebook a besoin des bonnes bibliothèques et de votre identifiant Hugging Face. Cette partie met en place les deux.

**Définitions.**

- Environnement virtuel : dossier isolé contenant les bibliothèques d'un projet, pour ne pas perturber les autres.
- Token Hugging Face : clé personnelle qui prouve que vous avez un compte. Elle sert à télécharger les modèles, surtout ceux à licence restreinte.

**Démarche.** Créer l'environnement, installer les bibliothèques, écrire le token dans la première cellule du notebook.

### Q0.1 — Installer les bibliothèques

Créez un environnement virtuel, activez-le, puis installez les paquets.

```
pip install langchain langchain-huggingface transformers torch accelerate pydantic pandas
```

Indication : `python -m venv .venv`, activation, puis `pip install`.

Résultat attendu : `pip list` affiche `langchain`, `langchain-huggingface`, `transformers` et `torch`.

### Q0.2 — Renseigner le token

Sur huggingface.co, créez un token de type « Read » (Settings, Access Tokens). Écrivez-le directement dans la première cellule de `tp1.ipynb`. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : collez votre token ici
os.environ["HF_TOKEN"] = HF_TOKEN     # les bibliothèques HF lisent cette variable
```

Indication : `os.environ` est le dictionnaire des variables d'environnement du processus.

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Comprendre une erreur d'import

Lancez l'import ci-dessous. Si une `ModuleNotFoundError` apparaît, lisez le message. Question : que signifie-t-il, et quelle commande le corrige ?

```python
from langchain_huggingface import ChatHuggingFace
```

Indication : le nom du module (avec `_`) correspond au nom du paquet pip (avec `-`).

Résultat attendu : l'import réussit après installation.

---

## Partie 1 — Initialiser et invoquer un modèle

**Objectif.** Se faire une idée des modèles existants, charger le plus léger, puis comprendre la différence entre l'objet `llm` (texte vers texte) et l'objet `model` (chat, qui renvoie un `AIMessage`).

**Définitions.**

- Modèle de chat : modèle qui reçoit une liste de messages (utilisateur, assistant, système) et renvoie un nouveau message de type assistant.
- Exécution locale : le modèle est téléchargé une fois sur votre disque, puis calculé par votre processeur (CPU) ou carte graphique (GPU). Aucune donnée ne part sur Internet, et c'est gratuit.
- Pipeline : objet Hugging Face qui regroupe le modèle et son tokenizer (le découpeur de texte en tokens) pour produire du texte. Dans le TP, `llm` est ce pipeline, enveloppé par LangChain dans `HuggingFacePipeline`.
- Wrapper : classe qui entoure un autre objet pour lui donner une interface standard. `ChatHuggingFace` entoure `llm` pour qu'il comprenne des messages. Il applique aussi le chat template (le format exact, avec balises spéciales, que ce modèle attend). On obtient `model`.
- `AIMessage` : objet LangChain représentant un message écrit par le modèle. Il contient le texte (`content`) et des informations annexes (`response_metadata`, `id`...).
- Métadonnées : informations sur la génération (raison d'arrêt, nombre de tokens).

**Démarche.**

1. Explorer le Hub pour voir quels modèles existent.
2. Créer `llm` (pipeline), puis `model` (chat).
3. Appeler `llm` et `model` avec la même question et comparer ce qu'ils renvoient.
4. Inspecter l'`AIMessage` et ses métadonnées.

### Q1.1 — Explorer le Hub

Pour avoir une idée des modèles existants, ouvrez https://huggingface.co/models et filtrez sur *Text Generation*. Citez 3 modèles instruct de moins de 3 milliards de paramètres, avec leur licence.

Indication : triez par « Trending » et lisez la fiche de chaque modèle (taille, licence).

Résultat attendu : un tableau de 3 lignes (nom, taille, licence).

### Q1.2 — Charger le modèle

Le premier lancement télécharge environ 1 Go et peut prendre quelques minutes. Les suivants lisent le cache local. Question : pourquoi le premier chargement est-il long, et où le modèle est-il stocké ? Indice : `~/.cache/huggingface`.

```python
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = HuggingFacePipeline.from_model_id(
    model_id=...,                 # TODO : utiliser MODEL_ID
    task="text-generation",       # le modèle génère du texte
    pipeline_kwargs={
        "max_new_tokens": 256,    # longueur maximale de la réponse, en tokens
        "return_full_text": False # ne pas répéter le prompt dans la sortie
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(llm)` affiche `HuggingFacePipeline` et `type(model)` affiche `ChatHuggingFace`.

### Q1.3 — Invoquer le llm (texte vers texte)

Envoyez la question « What's the capital of the Moon? » directement à `llm`. Stockez le résultat dans `response_llm`, affichez-le et indiquez son type.

```python
response_llm = ...        # TODO : llm.invoke(...)
print(type(response_llm))
print(response_llm)
```

Indication : `llm.invoke("...")` et `type(...)`. Le `llm` reçoit un texte brut, sans chat template.

Résultat attendu : une simple chaîne de caractères (`str`). Le texte peut être une continuation étrange de la question, car le modèle n'a pas reçu le format de chat.

### Q1.4 — Invoquer le model (chat)

Envoyez la même question à `model`. Stockez le résultat dans `response`. Affichez `type(response)`, puis `response` avec `pprint` pour voir tous les champs de l'objet.

```python
from pprint import pprint

response = ...        # TODO : appeler model.invoke(...)
print(type(response))
pprint(response)
```

Indication : `pprint` (pretty print) affiche un objet complexe de façon lisible, un champ par ligne.

Résultat attendu : le type est `AIMessage`. Le `pprint` montre au minimum les champs `content` (le texte), `response_metadata` et `id`.

### Q1.5 — Extraire le texte

Affichez uniquement le texte de la réponse. Quelle différence avec `response_llm` de la Q1.3 ?

```python
# TODO : afficher le texte de response
```

Indication : l'attribut `.content`.

Résultat attendu : une chaîne de caractères. Le chat renvoie un objet `AIMessage` (texte plus informations), alors que `llm` renvoie seulement du texte.

### Q1.6 — Lire les métadonnées

Affichez `response.response_metadata` avec `pprint`. Que contient-il ?

```python
# TODO : pprint(...) de response_metadata
```

Indication : avec un modèle local, ce dictionnaire est souvent vide ou presque. Les API distantes y mettent le nom du modèle, le nombre de tokens, la raison d'arrêt. Ici, personne ne les calcule pour vous.

Résultat attendu : un dictionnaire vide ou très pauvre. C'est normal : expliquez pourquoi.

### Q1.7 — Rôle de `llm` et de `model`

Quelle est la différence entre `HuggingFacePipeline` (`llm`) et `ChatHuggingFace` (`model`) ? Pourquoi a-t-on besoin du second ? Appuyez-vous sur vos résultats des Q1.3 et Q1.4.

Indication : pensez au chat template et à la liste de messages.

Résultat attendu : `llm` fait texte vers texte. `model` accepte des messages, applique le chat template et renvoie un `AIMessage`.

### Q1.8 — Analyser la réponse

La Lune n'a pas de capitale. Le modèle l'a-t-il reconnu ? Commentez (hallucination, refus, humour). Pourquoi un modèle de 0.5B hallucine-t-il plus facilement qu'un gros modèle ?

Indication : un LLM prédit le texte probable, il ne vérifie pas les faits.

Résultat attendu : un commentaire argumenté.

---

## Partie 2 — Personnaliser le modèle

**Objectif.** Comprendre comment la température, le tirage aléatoire et la longueur maximale changent les réponses. Avec un modèle local, vous contrôlez vous-même ces paramètres, alors que certains services en ligne les fixent.

**Définitions.**

- Température : réglage du hasard. Basse, le modèle choisit presque toujours le token le plus probable (réponses stables). Haute, il prend plus de risques (réponses variées, parfois farfelues).
- `do_sample` : si `True`, le modèle tire au sort parmi les tokens probables. Si `False`, il prend toujours le plus probable (déterministe, la température est ignorée).
- `max_new_tokens` : plafond de longueur de la réponse.

**Démarche.** Recréer le modèle avec d'autres réglages, répéter la même question et comparer. Chaque appel à `model.invoke` renvoie un `AIMessage`.

### Q2.1 — Température élevée

Recréez `llm` avec `do_sample=True` et `temperature=1.0` dans `pipeline_kwargs`, puis réentourez-le avec `ChatHuggingFace`.

```python
llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_ID,
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "return_full_text": False,
        # TODO : ajouter do_sample et temperature
    },
)
model = ...   # TODO : ChatHuggingFace(llm=llm)
```

Indication : ajoutez les deux clés au dictionnaire `pipeline_kwargs` de la Q1.2.

Résultat attendu : le modèle se recharge sans erreur.

### Q2.2 — Mesurer la variabilité

Posez 3 fois la même question. Les réponses sont-elles identiques ?

```python
for _ in range(3):
    # TODO : invoquer model et afficher le texte de la réponse
    ...
```

Indication : une boucle `for _ in range(3):` et `.content` pour lire le texte.

Résultat attendu : 3 réponses nettement différentes les unes des autres.

### Q2.3 — Température basse

Refaites l'expérience avec `do_sample=False`. Comparez la variabilité avec la Q2.2 et expliquez le rôle de `do_sample` et de la température.

```python
llm = ...     # TODO : même pipeline qu'en Q2.1, avec do_sample=False (sans temperature)
model = ...   # TODO : ChatHuggingFace(llm=llm)

for _ in range(3):
    # TODO : invoquer model et afficher le texte de la réponse
    ...
```

Indication : avec `do_sample=False`, ne passez pas `temperature`.

Résultat attendu : 3 réponses identiques. La différence entre les deux réglages est clairement visible.

### Q2.4 — Longueur maximale

Testez `max_new_tokens=20`, puis `512`. Notez l'effet sur la réponse et sur le temps.

```python
import time

for n in (20, 512):
    # TODO : recréer llm et model avec max_new_tokens=n (et do_sample=False)
    debut = time.perf_counter()
    # TODO : invoquer model et récupérer le texte
    duree = time.perf_counter() - debut
    print(n, round(duree, 1), "s")
```

Indication : `time.perf_counter()` renvoie l'heure en secondes. La différence entre deux appels donne la durée.

Résultat attendu : avec 20 tokens la réponse est coupée. Avec 512, elle est plus longue ou égale, et le temps augmente.

---

## Partie 3 — Créer et invoquer un agent

**Objectif.** Passer de « un appel à un modèle » à « un agent » qui gère les messages et prépare l'ajout de consignes, d'outils ou d'un format de sortie.

**Définitions.**

- Agent : programme construit autour d'un modèle qui gère une conversation et peut recevoir des instructions permanentes, des outils ou un format de sortie. Ici, sans outils.
- Message : objet avec un rôle et un contenu. `HumanMessage` vient de l'utilisateur, `AIMessage` du modèle, `SystemMessage` des consignes.
- État de l'agent : dictionnaire contenant la clé `messages`, la conversation complète.

**Démarche.** Créer l'agent, l'invoquer avec une liste de messages, lire la structure de la réponse, extraire le dernier message.

### Q3.1 — Créer l'agent

Importez `create_agent` et créez un agent avec votre modèle (celui de la Q1.2, avec `ChatHuggingFace`).

```python
from langchain.agents import create_agent

agent = ...   # TODO : create_agent(model=model)
```

Indication : `model` est l'objet `ChatHuggingFace`, pas une chaîne de caractères.

Résultat attendu : pas d'erreur.

### Q3.2 — Objet ou chaîne de caractères ?

Avec OpenAI, on peut écrire `create_agent("gpt-5-nano")`. Ici, nous passons un objet. Pourquoi ? Quand une chaîne de caractères serait-elle possible ?

Indication : une chaîne de caractères ne dit pas où est le modèle local ni quels réglages utiliser.

Résultat attendu : une explication de 1 à 2 phrases.

### Q3.3 — Invoquer l'agent

Importez `HumanMessage` et envoyez la question sur la Lune.

```python
from langchain.messages import HumanMessage

response = agent.invoke({"messages": [...]})   # TODO
```

Indication : le contenu se passe avec le paramètre `content` : `HumanMessage(content='xxx')`.

Résultat attendu : un dictionnaire contenant la clé `messages`.

### Q3.4 — Lire la structure

Affichez `response` avec `pprint`. Décrivez les clés et les types de messages de la liste.

```python
# TODO : pprint(response)
```

Indication : vous devez trouver un `HumanMessage` (votre question) et un `AIMessage` (la réponse du modèle).

Résultat attendu : une description de la structure.

### Q3.5 — Extraire la réponse finale

Affichez le texte du dernier message. Pourquoi l'indice `-1` est-il plus sûr qu'un indice fixe ?

```python
# TODO : afficher le texte du dernier message de response["messages"]
```

Indication : `response["messages"][-1].content`.

Résultat attendu : la réponse du modèle en texte.

---

## Partie 4 — Gérer l'historique de conversation

**Objectif.** Voir que le modèle n'a pas de mémoire propre, et qu'on simule une discussion en renvoyant tout l'historique.

**Définitions.**

- Stateless (sans état) : le modèle ne garde rien entre deux appels.
- Historique : liste des messages précédents, renvoyée à chaque appel.
- Fenêtre de contexte : nombre maximal de tokens que le modèle peut lire en une fois (question, historique et réponse inclus). Au-delà, le début est coupé ou l'appel échoue.

**Démarche.** Construire une conversation à la main, l'envoyer à l'agent, tester sans historique, puis mesurer la taille d'un historique en tokens.

### Q4.1 — Construire la conversation

Importez `AIMessage`. Créez la liste `conversation` de trois messages :

1. `HumanMessage` : « What's the capital of the Moon? »
2. `AIMessage` : « The capital of the Moon is Luna City. »
3. `HumanMessage` : « Interesting, tell me more about Luna City »

```python
from langchain.messages import AIMessage

conversation = [
    # TODO
]
```

Indication : `AIMessage(content='...')`.

Résultat attendu : une liste de 3 objets message.

### Q4.2 — Invoquer avec l'historique

Invoquez l'agent avec `conversation` et affichez la réponse finale. Le modèle tient-il compte du `AIMessage` que vous avez écrit ?

```python
response = ...   # TODO : agent.invoke({"messages": conversation})
# TODO : afficher le texte du dernier message
```

Indication : `agent.invoke({"messages": conversation})`.

Résultat attendu : une réponse qui parle de Luna City.

### Q4.3 — Tester sans historique

Envoyez uniquement le dernier message (« Interesting, tell me more about Luna City »). Que se passe-t-il ? Que prouve ce test sur les LLM ?

```python
alone = [...]    # TODO : une liste avec un seul HumanMessage
# TODO : invoquer l'agent avec alone et afficher la réponse
```

Indication : ne passez qu'un seul `HumanMessage`.

Résultat attendu : le modèle ne sait pas de quelle ville on parle, ou invente autre chose.

### Q4.4 — Mesurer l'historique en tokens

Chaque message envoyé consomme une partie de la fenêtre de contexte. Cette question vous fait mesurer cette consommation et en tirer une conclusion.

1. Trouvez la taille de la fenêtre de contexte de `Qwen/Qwen2.5-0.5B-Instruct` sur sa fiche Hugging Face (cherchez « context length »).
2. Comptez les tokens de votre `conversation` de la Q4.1.
3. Estimez le nombre de tours de ce type qui tiendraient dans la fenêtre.

```python
tokenizer = llm.pipeline.tokenizer       # le découpeur de texte en tokens du modèle

texte = " ".join(m.content for m in conversation)
nb_tokens = len(tokenizer.encode(texte))  # TODO : afficher nb_tokens
```

Indication : divisez la taille de la fenêtre par `nb_tokens` pour estimer le nombre de tours.

Résultat attendu : une taille de fenêtre en milliers de tokens (valeur lue sur la fiche), un `nb_tokens` de quelques dizaines, et une phrase de conclusion : quand l'historique dépasse la fenêtre, le début de la conversation est perdu et le modèle ne s'en souvient plus.

---

## Partie 5 — Streaming

**Objectif.** Afficher la réponse au fur et à mesure de sa génération, au lieu d'attendre la fin.

**Définitions.**

- Streaming : envoi de la réponse par petits morceaux dès qu'ils sont produits.
- Itérateur (générateur) : objet qu'on parcourt avec `for`. Ici, `agent.stream(...)` ne calcule rien tant qu'on ne le parcourt pas, et fournit un élément à chaque tour de boucle.
- `token` : un morceau de message (un `AIMessageChunk`). Son attribut `token.content` est le petit bout de texte reçu. Il peut être vide pour certains morceaux.
- `metadata` : dictionnaire d'informations techniques sur ce morceau, notamment le nœud de l'agent qui l'a produit.
- `stream_mode="messages"` : demande à l'agent de renvoyer les morceaux de messages un par un.
- `print(x, end="", flush=True)` : `end=""` supprime le retour à la ligne automatique de `print`, pour que les morceaux se suivent sur la même ligne. `flush=True` force l'affichage immédiat, sans attendre que Python vide sa mémoire tampon.

**Démarche.** Observer un seul élément du flux, puis écrire la boucle qui affiche tout le texte.

### Q5.1 — Observer un élément du flux

Créez le flux avec la question « Tell me all about Luna City, the capital of the Moon ». Récupérez le premier élément et affichez le type de `token`, son contenu et `metadata`.

```python
question = HumanMessage(content="Tell me all about Luna City, the capital of the Moon")

flux = agent.stream({"messages": [question]}, stream_mode="messages")
print(type(flux))                 # un générateur : rien n'est encore calculé

token, metadata = next(flux)      # récupère le premier élément du flux
# TODO : afficher type(token), token.content et metadata
```

Indication : `next(flux)` récupère un élément. Il renvoie un couple `(token, metadata)`, que l'on décompose en deux variables.

Résultat attendu : `type(flux)` est un générateur. `token` est un `AIMessageChunk` au contenu court, parfois vide. `metadata` est un dictionnaire.

### Q5.2 — Écrire la boucle d'affichage

Parcourez tout le flux et affichez le texte reçu, morceau par morceau, sur une seule ligne.

```python
flux = agent.stream({"messages": [question]}, stream_mode="messages")

for token, metadata in flux:
    # TODO : si token.content n'est pas vide,
    #        l'afficher avec print(token.content, end="", flush=True)
    ...
```

Indication : un texte vide est considéré comme faux par Python, donc `if token.content:` suffit pour ignorer les morceaux vides.

Résultat attendu : le texte de la réponse apparaît progressivement dans la sortie de la cellule. Si tout arrive d'un seul bloc, le modèle ne supporte pas le streaming token par token : c'est normal, et vous pouvez essayer `model.stream("...")`.

### Q5.3 — Lire les metadata

Pour les 3 premiers éléments du flux, affichez `metadata`, puis uniquement `metadata["langgraph_node"]`. Que représente cette valeur ?

```python
flux = agent.stream({"messages": [question]}, stream_mode="messages")

for i, (token, metadata) in enumerate(flux):
    # TODO : afficher metadata puis metadata["langgraph_node"]
    if i == 2:
        break      # on s'arrête après 3 éléments
```

Indication : `enumerate` ajoute un compteur `i` à chaque élément, et `break` arrête la boucle.

Résultat attendu : un dictionnaire de clés techniques. La clé `langgraph_node` donne le nom du nœud de l'agent qui a produit le morceau, typiquement `model`. Les autres clés (numéro d'étape, informations sur le modèle) peuvent varier selon la version.

### Q5.4 — Utilité du streaming

Pourquoi le streaming améliore-t-il l'expérience utilisateur ? Donnez un cas où il est indispensable.

Indication : pensez à une réponse qui met 30 secondes à se générer.

Résultat attendu : une explication et un exemple.

---

## Partie 6 — System prompt

**Objectif.** Orienter le comportement du modèle avec une consigne permanente.

**Définitions.**

- System prompt : consigne envoyée avant la conversation. L'agent la transforme en `SystemMessage` placé au début de la liste de messages. Elle fixe le rôle, le ton et les règles.
- Prompt engineering : art de rédiger les prompts pour obtenir de meilleures réponses.

**Démarche.** Recopier le token et le chargement du modèle (Q0.2 et Q1.2) en tête de `prompting.ipynb`. Puis obtenir une réponse sans system prompt (référence), ajouter un system prompt et comparer.

### Q6.1 — Préparer le notebook

Créez un agent sans system prompt, puis définissez la question.

```python
from langchain.agents import create_agent
from langchain.messages import HumanMessage

agent = ...      # TODO : create_agent(model=model)
question = ...   # TODO : HumanMessage(content="What's the capital of the moon?")
```

Indication : même code que dans la Partie 3.

Résultat attendu : pas d'erreur.

### Q6.2 — Réponse de référence

Invoquez l'agent avec `question` et affichez le texte du dernier message. Gardez cette réponse.

```python
response = ...   # TODO : agent.invoke(...)
# TODO : afficher le texte du dernier message
```

Indication : `response["messages"][-1].content`.

Résultat attendu : une réponse générale, sans style particulier.

### Q6.3 — Ajouter un system prompt

Créez un second agent, `scifi_agent`, avec un system prompt.

`create_agent` prend ici deux arguments :

- `model` : l'objet `ChatHuggingFace` (le même qu'avant).
- `system_prompt` : une chaîne de caractères qui décrit le rôle du modèle. C'est un texte libre, sans format imposé. Un bon system prompt dit qui est le modèle (« You are... »), ce qu'il doit faire (« create a capital city... ») et, si besoin, les contraintes (langue, longueur).

Utilisez exactement ce system prompt :

```python
system_prompt = "You are a science fiction writer, create a capital city at the users request."

scifi_agent = create_agent(
    model=...,           # TODO
    system_prompt=...,   # TODO
)
```

Ici, « You are a science fiction writer » donne le rôle, et « create a capital city at the users request » donne la tâche : l'utilisateur donne un lieu, le modèle invente sa capitale.

Indication : les deux arguments se passent par nom : `system_prompt=system_prompt`.

Résultat attendu : pas d'erreur. L'agent est créé et prêt à être invoqué.

### Q6.4 — Comparer

Invoquez `scifi_agent` avec la même question (`question`) et comparez avec la Q6.2. Quel est le rôle du system prompt ? Un petit modèle le respecte-t-il toujours ?

```python
# TODO : invoquer scifi_agent avec question et afficher le texte de la réponse
```

Indication : cherchez les changements de ton et de contenu.

Résultat attendu : une réponse plus créative, avec un commentaire de comparaison.

---

## Partie 7 — Few-shot prompting

**Objectif.** Guider le modèle en lui montrant des exemples de réponses attendues.

**Définitions.**

- Zero-shot : aucun exemple, juste la consigne.
- Few-shot : quelques exemples (entrée, sortie) placés dans le prompt. Le modèle imite leur forme.

**Démarche.** Ajouter deux exemples au system prompt, observer le changement, puis en ajouter un troisième.

### Q7.1 — Écrire le prompt few-shot

Complétez le system prompt avec deux exemples : la capitale de Mars est Marsialis, celle de Venus est Venusovia.

```python
system_prompt = """
You are a science fiction writer, create a space capital city at the users request.

User: What is the capital of mars?
Scifi Writer: ...      # TODO

User: ...              # TODO
Scifi Writer: ...      # TODO
"""
```

Indication : les exemples vont dans la même chaîne de caractères que la consigne.

Résultat attendu : une chaîne de caractères contenant la consigne et les deux exemples.

### Q7.2 — Tester

Recréez `scifi_agent` avec ce prompt et posez la question sur la Lune.

```python
scifi_agent = ...   # TODO : create_agent(model=model, system_prompt=system_prompt)
# TODO : invoquer scifi_agent avec question et afficher le texte de la réponse
```

Indication : même code que la Q6.3.

Résultat attendu : une réponse très courte, un nom de ville inventé.

### Q7.3 — Analyser

Quelle forme prend la réponse (longueur, format) ? Expliquez comment les exemples guident le modèle.

Indication : comparez avec la Q6.4.

Résultat attendu : un commentaire sur l'imitation du format.

### Q7.4 — Aller plus loin

Ajoutez un troisième exemple (Jupiter). Observez-vous un changement ? Citez une limite du few-shot avec un petit modèle.

```python
system_prompt = """
...   # TODO : reprendre le prompt de la Q7.1 et ajouter un exemple pour Jupiter
"""
scifi_agent = ...   # TODO : recréer l'agent et le tester
```

Indication : testez plusieurs planètes et regardez si le modèle recopie un exemple.

Résultat attendu : une observation et une limite.

---

## Partie 8 — Prompts structurés

**Objectif.** Obtenir des réponses organisées en champs, en imposant le format dans le prompt.

**Définitions.**

- Prompt structuré : prompt qui décrit précisément les champs de la réponse, leur nom et leur contenu.
- Limite : le format n'est qu'une demande en texte, donc le modèle peut l'ignorer.

**Démarche.** Écrire le prompt avec le format exact, tester sur plusieurs astres, juger la fiabilité.

### Q8.1 — Définir le format

Écrivez un system prompt qui force le modèle à répondre sous la forme de quatre lignes, une par champ. Votre prompt doit contenir, dans cet ordre :

1. Le rôle et la tâche : « You are a science fiction writer, create a space capital city at the users request. »
2. La consigne de format : une phrase qui dit de respecter la structure ci-dessous et de ne rien écrire d'autre (pas d'introduction, pas de conclusion).
3. Les quatre champs, un par ligne, avec leur nom exact suivi de deux-points puis d'une description de ce qu'on attend :
   - `Name:` le nom de la capitale
   - `Location:` où elle se trouve
   - `Vibe:` 2 à 3 mots décrivant son ambiance
   - `Economy:` ses principales industries
4. Facultatif : un exemple de réponse complète pour une autre planète, pour que le modèle voie le format.

```python
system_prompt = """
You are a science fiction writer, create a space capital city at the users request.

Please keep to the structure below and write nothing else.   # TODO : adapter à votre formulation

Name: ...        # TODO : description du champ
Location: ...    # TODO
Vibe: ...        # TODO
Economy: ...     # TODO
"""
```

Une réponse correcte ressemble à ceci (exemple inventé, valeurs fictives) :

```
Name: Marsialis
Location: Valles Marineris, Mars
Vibe: dusty, ambitious
Economy: mining, terraforming
```

Indication : plus le prompt est précis sur le nom des champs et sur l'interdiction d'ajouter du texte, plus le résultat est régulier.

Résultat attendu : une chaîne de caractères avec le rôle, la consigne de format et les quatre champs.

### Q8.2 — Tester sur la Lune

Créez l'agent avec ce prompt et posez la question sur la Lune.

```python
struct_agent = ...   # TODO : create_agent(model=model, system_prompt=system_prompt)
# TODO : invoquer struct_agent avec question et afficher le texte de la réponse
```

Indication : même code que la Q6.3.

Résultat attendu : une réponse en quatre lignes, une par champ.

### Q8.3 — Tester la fiabilité

Testez Mars, Jupiter et Pluton. Le format est-il toujours respecté ? Quelle est la limite d'un format imposé uniquement par le prompt ?

```python
for body in ["Mars", "Jupiter", "Pluto"]:
    q = HumanMessage(content=f"What is the capital of {body}?")
    # TODO : invoquer struct_agent avec q et afficher le texte de la réponse
    ...
```

Indication : une boucle sur la liste des astres. Une f-string insère la valeur de `body` dans le texte.

Résultat attendu : un tableau « format respecté ? » et une conclusion.

---

## Partie 9 — Sortie structurée avec Pydantic

**Objectif.** Obtenir un objet Python (avec des attributs) au lieu d'un texte à découper à la main.

**Définitions.**

- Pydantic : bibliothèque qui décrit des données avec des types (`str`, `int`, `list[str]`) et les vérifie à la création.
- Sortie structurée : réponse du modèle convertie directement en objet Pydantic.
- Output parser : outil qui lit le texte du modèle et le convertit en objet. Il fournit aussi des instructions de format à ajouter au prompt.
- Tool calling : capacité de certains modèles à appeler des fonctions. La sortie structurée native de `create_agent` en dépend, et les petits modèles locaux la gèrent mal.

**Démarche.** Décrire les champs avec Pydantic, tester la méthode native (elle peut échouer), utiliser un parser en alternative, gérer les mauvaises réponses.

### Q9.1 — Décrire les données

Définissez `CapitalInfo` avec quatre champs de type `str`.

```python
from pydantic import BaseModel

class CapitalInfo(BaseModel):
    name: str
    ...   # TODO : location, vibe, economy
```

Indication : un champ s'écrit `nom: type`.

Résultat attendu : `CapitalInfo(name="a", location="b", vibe="c", economy="d")` fonctionne.

### Q9.2 — Méthode native

Créez un agent avec `response_format=CapitalInfo` et posez la question sur la Lune. Affichez `response["structured_response"]`. Que se passe-t-il avec votre modèle ?

```python
try:
    native = ...   # TODO : create_agent(model=model, response_format=CapitalInfo)
    r = ...        # TODO : invoquer native avec une question sur la Lune
    print(r["structured_response"])
except Exception as e:
    print("Erreur :", e)
```

Indication : le `try/except` affiche l'erreur au lieu de planter.

Résultat attendu : soit un objet `CapitalInfo`, soit une erreur liée au tool calling.

### Q9.3 — Méthode alternative avec parser

Créez un parser Pydantic et récupérez ses instructions de format, puis ajoutez-les à votre system prompt.

```python
from langchain_core.output_parsers import PydanticOutputParser

parser = ...   # TODO : PydanticOutputParser(pydantic_object=CapitalInfo)
instructions = parser.get_format_instructions()

sys_txt = "You are a science fiction writer, create a capital city at the users request.\n" + instructions
```

Indication : concaténez avec une f-string ou avec `+`.

Résultat attendu : un prompt qui décrit le schéma JSON attendu.

### Q9.4 — Parser la réponse

Invoquez le modèle avec ce prompt, puis passez le texte reçu à `parser.parse(...)`. Quel est le type du résultat ?

```python
from langchain.messages import SystemMessage

msgs = [
    SystemMessage(content=sys_txt),
    ...   # TODO : un HumanMessage avec la question sur la Lune
]
reponse = ...   # TODO : model.invoke(msgs)
info = ...      # TODO : parser.parse(reponse.content)
print(type(info))
```

Indication : `model.invoke([...])` accepte une liste avec un `SystemMessage` et un `HumanMessage`.

Résultat attendu : un objet `CapitalInfo`.

### Q9.5 — Utiliser les champs

Affichez la phrase « {name} is a city located at {location} » à partir de l'objet.

```python
# TODO : print(f"... {info.name} ... {info.location}")
```

Indication : une f-string.

Résultat attendu : une phrase complète.

### Q9.6 — Gérer l'échec

Si le modèle renvoie un JSON invalide, le parser lève une `OutputParserException`. Ajoutez un `try/except` avec 2 tentatives.

```python
from langchain_core.exceptions import OutputParserException

def ask_capital(body):
    msgs = [SystemMessage(content=sys_txt),
            HumanMessage(content=f"What is the capital of {body}?")]
    for _ in range(2):
        # TODO : essayer de parser la réponse, passer à la tentative suivante en cas d'erreur
        ...
    return None
```

Indication : `try:` ... `except OutputParserException: continue`.

Résultat attendu : le programme ne plante plus et renvoie `None` si les 2 tentatives échouent.

### Q9.7 — Comparer avec la Partie 8

Pourquoi la sortie structurée est-elle plus fiable pour un programme qu'un prompt structuré ?

Indication : comparez découper du texte à la main et lire un attribut.

Résultat attendu : une explication de 1 à 2 phrases.

### Q9.8 — Étendre le modèle

Ajoutez `population: int` et `tags: list[str]`. Que se passe-t-il à l'exécution ? Que se passerait-il si le modèle renvoyait une valeur non convertible en entier ?

```python
class CapitalInfo(BaseModel):
    name: str
    location: str
    vibe: str
    economy: str
    # TODO : ajouter population et tags
```

Indication : Pydantic convertit quand c'est possible, sinon il lève une `ValidationError`.

Résultat attendu : un commentaire sur le comportement observé.

---

## Partie 10 — Mini-projet de synthèse

**Objectif.** Combiner few-shot, sortie structurée et fonction Python dans un petit programme complet.

**Démarche.** Assembler les éléments des Parties 7 et 9 dans une fonction, puis la tester sur plusieurs astres.

### Q10.1 — Construire le générateur

Créez un générateur de capitales spatiales qui combine un system prompt avec 2 exemples, la classe `CapitalInfo` et le parser, avec le modèle Qwen 0.5B.

```python
sys_txt = """
...   # TODO : consigne + 2 exemples (Partie 7) + parser.get_format_instructions() (Partie 9)
"""
```

Indication : réutilisez les prompts de la Partie 7 et les instructions du parser de la Partie 9.

Résultat attendu : un prompt unique contenant consigne, exemples et format.

### Q10.2 — Écrire la fonction

```python
def describe_capital(planet):
    """
    Génère une capitale pour un astre et la décrit en une phrase.

    Args:
        planet: str, nom de l'astre, par exemple "Mars"

    Returns:
        str, une phrase décrivant la capitale
    """
    # TODO : invoquer le modèle, parser, formater la phrase
    ...
```

Indication : reprenez la boucle de reprise de la Q9.6.

Résultat attendu : `describe_capital("Mars")` renvoie une phrase de la forme « X is a city located at Y ».

### Q10.3 — Tester

Testez sur 3 astres et présentez les résultats dans un tableau `pandas`.

```python
import pandas as pd

rows = [
    # TODO : un dictionnaire {"astre": ..., "description": ...} par astre
]
print(pd.DataFrame(rows))
```

Indication : `pandas.DataFrame` à partir d'une liste de dictionnaires.

Résultat attendu : un tableau de 3 lignes.

### Q10.4 — Conclure

Résumez ce que vous avez appris sur les modèles, les agents, le prompting et les sorties structurées. Comparez l'exécution locale (gratuite, plus lente, moins précise) avec une API distante (rapide, payante).

Indication : citez au moins un problème rencontré avec le petit modèle.

Résultat attendu : une conclusion écrite.

---

## Pour aller plus loin

- Remplacer Qwen 0.5B par `Qwen/Qwen2.5-1.5B-Instruct` et comparer qualité et vitesse, si votre PC le permet.
- Ajouter un outil (une fonction Python) à l'agent et observer si un petit modèle sait l'appeler.
- Faire tourner le modèle sur GPU (`device=0`) si votre machine en a un.

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `HuggingFacePipeline.from_model_id(...)` | Télécharge et charge un modèle Hugging Face en local (`llm`, texte vers texte). | `HuggingFacePipeline.from_model_id(model_id=MODEL_ID, task="text-generation")` |
| `ChatHuggingFace(llm=...)` | Wrapper qui rend le modèle utilisable avec des messages, applique le chat template et renvoie un `AIMessage`. | `model = ChatHuggingFace(llm=llm)` |
| `model.invoke(x)` | Envoie un prompt ou des messages et renvoie la réponse complète. | `model.invoke("Hello")` |
| `model.stream(x)` | Renvoie la réponse morceau par morceau. | `for chunk in model.stream("Hello"):` |
| `create_agent(model=..., system_prompt=...)` | Construit un agent autour du modèle, avec une consigne permanente facultative. | `create_agent(model=model)` |
| `HumanMessage`, `AIMessage`, `SystemMessage` | Messages utilisateur, assistant et système. | `HumanMessage(content='Hi')` |
| `pprint(x)` | Affiche un objet complexe de façon lisible. | `pprint(response)` |
| `response.content` | Texte d'un message. | `response.content` |
| `response_metadata` | Informations techniques sur la génération (souvent vide en local). | `response.response_metadata` |
| `next(flux)` | Récupère l'élément suivant d'un générateur. | `token, metadata = next(flux)` |
| `print(x, end="", flush=True)` | Affiche sans retour à la ligne et immédiatement. | `print(token.content, end="", flush=True)` |
| `tokenizer.encode(texte)` | Découpe un texte en tokens et renvoie leurs identifiants. | `len(tokenizer.encode("Hello"))` |
| `BaseModel` (Pydantic) | Classe de base pour décrire des données typées. | `class CapitalInfo(BaseModel):` |
| `PydanticOutputParser` | Convertit le texte du modèle en objet Pydantic. | `parser.parse(texte)` |
| `get_format_instructions()` | Texte qui décrit au modèle le format JSON attendu. | `parser.get_format_instructions()` |
| `temperature`, `do_sample`, `max_new_tokens` | Réglages du hasard, du tirage et de la longueur. | `{"do_sample": True, "temperature": 1.0}` |

---

# Correction

Les sorties d'un modèle varient d'une exécution à l'autre : les « résultats attendus » sont qualitatifs et n'ont pas été validés par exécution.

```python
# ---------- Partie 0 ----------
import os
HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"
os.environ["HF_TOKEN"] = HF_TOKEN

# ---------- Partie 1 ----------
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from pprint import pprint

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_ID, task="text-generation",
    pipeline_kwargs={"max_new_tokens": 256, "return_full_text": False},
)
model = ChatHuggingFace(llm=llm)

response_llm = llm.invoke("What's the capital of the Moon?")
print(type(response_llm), response_llm)          # str

response = model.invoke("What's the capital of the Moon?")
print(type(response))                            # AIMessage
pprint(response)
print(response.content)
pprint(response.response_metadata)               # souvent vide en local

# ---------- Partie 2 ----------
import time

def make_model(model_id, **gen_kwargs):
    kwargs = {"max_new_tokens": 256, "return_full_text": False, **gen_kwargs}
    llm = HuggingFacePipeline.from_model_id(
        model_id=model_id, task="text-generation", pipeline_kwargs=kwargs)
    return ChatHuggingFace(llm=llm)

m_hot = make_model(MODEL_ID, do_sample=True, temperature=1.0)
for _ in range(3):
    print(m_hot.invoke("What's the capital of the Moon?").content, "\n---")
m_cold = make_model(MODEL_ID, do_sample=False)
for _ in range(3):
    print(m_cold.invoke("What's the capital of the Moon?").content, "\n---")
for n in (20, 512):
    m = make_model(MODEL_ID, max_new_tokens=n, do_sample=False)
    t0 = time.perf_counter()
    out = m.invoke("What's the capital of the Moon?").content
    print(n, round(time.perf_counter() - t0, 1), "s", len(out))

# ---------- Partie 3 ----------
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage

agent = create_agent(model=model)
response = agent.invoke({"messages": [HumanMessage(content="What's the capital of the Moon?")]})
pprint(response)
print(response["messages"][-1].content)

# ---------- Partie 4 ----------
conversation = [
    HumanMessage(content="What's the capital of the Moon?"),
    AIMessage(content="The capital of the Moon is Luna City."),
    HumanMessage(content="Interesting, tell me more about Luna City"),
]
print(agent.invoke({"messages": conversation})["messages"][-1].content)
alone = [HumanMessage(content="Interesting, tell me more about Luna City")]
print(agent.invoke({"messages": alone})["messages"][-1].content)

tokenizer = llm.pipeline.tokenizer
texte = " ".join(m.content for m in conversation)
nb_tokens = len(tokenizer.encode(texte))
print(nb_tokens)

# ---------- Partie 5 ----------
question = HumanMessage(content="Tell me all about Luna City, the capital of the Moon")

flux = agent.stream({"messages": [question]}, stream_mode="messages")
print(type(flux))
token, metadata = next(flux)
print(type(token), repr(token.content), metadata)

flux = agent.stream({"messages": [question]}, stream_mode="messages")
for token, metadata in flux:
    if token.content:
        print(token.content, end="", flush=True)

flux = agent.stream({"messages": [question]}, stream_mode="messages")
for i, (token, metadata) in enumerate(flux):
    print(metadata)
    print(metadata["langgraph_node"])
    if i == 2:
        break

# ---------- Partie 6 ----------
question = HumanMessage(content="What's the capital of the moon?")
print(agent.invoke({"messages": [question]})["messages"][-1].content)
system_prompt = "You are a science fiction writer, create a capital city at the users request."
scifi_agent = create_agent(model=model, system_prompt=system_prompt)
print(scifi_agent.invoke({"messages": [question]})["messages"][-1].content)

# ---------- Partie 7 ----------
system_prompt = """
You are a science fiction writer, create a space capital city at the users request.

User: What is the capital of mars?
Scifi Writer: Marsialis

User: What is the capital of Venus?
Scifi Writer: Venusovia
"""
scifi_agent = create_agent(model=model, system_prompt=system_prompt)
print(scifi_agent.invoke({"messages": [question]})["messages"][-1].content)

# ---------- Partie 8 ----------
system_prompt = """
You are a science fiction writer, create a space capital city at the users request.

Please keep to the structure below and write nothing else (no introduction, no conclusion).

Name: The name of the capital city
Location: Where it is based
Vibe: 2-3 words to describe its vibe
Economy: Main industries
"""
struct_agent = create_agent(model=model, system_prompt=system_prompt)
for body in ["the Moon", "Mars", "Jupiter", "Pluto"]:
    q = HumanMessage(content=f"What is the capital of {body}?")
    print(struct_agent.invoke({"messages": [q]})["messages"][-1].content, "\n---")

# ---------- Partie 9 ----------
from pydantic import BaseModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException

class CapitalInfo(BaseModel):
    name: str
    location: str
    vibe: str
    economy: str

try:
    native = create_agent(model=model, response_format=CapitalInfo)
    r = native.invoke({"messages": [HumanMessage(content="What is the capital of The Moon?")]})
    print(r["structured_response"])
except Exception as e:
    print("Échec méthode native :", e)

parser = PydanticOutputParser(pydantic_object=CapitalInfo)
sys_txt = ("You are a science fiction writer, create a capital city at the users request.\n"
           + parser.get_format_instructions())

def ask_capital(body):
    msgs = [SystemMessage(content=sys_txt),
            HumanMessage(content=f"What is the capital of {body}?")]
    for _ in range(2):
        try:
            return parser.parse(model.invoke(msgs).content)
        except OutputParserException:
            continue
    return None

info = ask_capital("The Moon")
if info:
    print(f"{info.name} is a city located at {info.location}")

# ---------- Partie 10 ----------
import pandas as pd

def describe_capital(planet):
    """
    Génère une capitale pour un astre et la décrit en une phrase.

    Args:
        planet: str, nom de l'astre, par exemple "Mars"

    Returns:
        str, une phrase décrivant la capitale
    """
    info = ask_capital(planet)
    if info is None:
        return "Generation failed"
    return f"{info.name} is a city located at {info.location}"

rows = [{"astre": p, "description": describe_capital(p)} for p in ["Mars", "Venus", "Pluto"]]
print(pd.DataFrame(rows))
```

**Réponses aux questions de compréhension (notes enseignant).**

- Q0.3 : le message nomme le paquet manquant, à installer avec `pip install langchain-huggingface`.
- Q1.2 : le modèle (environ 1 Go) est téléchargé une fois puis mis en cache dans `~/.cache/huggingface`.
- Q1.3 et Q1.5 : `llm` renvoie une simple `str`. `model` renvoie un `AIMessage` (texte dans `.content`, plus des champs annexes).
- Q1.6 : en local, aucune API ne calcule les métadonnées (tokens, raison d'arrêt). Le dictionnaire est donc vide ou presque.
- Q1.7 : `HuggingFacePipeline` fait texte vers texte. `ChatHuggingFace` est le wrapper qui accepte des messages, applique le chat template et renvoie un `AIMessage`.
- Q1.8 : le modèle prédit un texte plausible sans vérifier les faits. Un petit modèle a moins de connaissances et invente davantage.
- Q2.3 : `do_sample=False` donne des sorties identiques. `do_sample=True` avec une température haute donne des sorties variées.
- Q3.2 : une chaîne de caractères ne précise pas le chargement local ni les réglages. Une chaîne de la forme `"fournisseur:modèle"` fonctionne pour les modèles accessibles par API.
- Q3.5 : `-1` désigne toujours le dernier message.
- Q4.3 : sans historique, le modèle ignore le contexte. Les LLM sont stateless.
- Q4.4 : la fiche du modèle donne la fenêtre de contexte. Au-delà, le début de la conversation est perdu.
- Q5.3 : `langgraph_node` est le nom du nœud de l'agent qui a produit le morceau (typiquement `model`).
- Q5.4 : le streaming réduit l'attente perçue (chatbot, longues réponses).
- Q6.4 : le system prompt fixe le rôle et le ton. Un petit modèle peut l'ignorer partiellement.
- Q7.3 : le modèle imite la forme des exemples (réponse courte, un nom seul).
- Q7.4 : le modèle peut recopier un exemple ou ignorer le format.
- Q8.3 : un format demandé en texte n'est pas garanti, d'où l'intérêt d'un parseur.
- Q9.2 : la sortie native repose sur le tool calling, mal géré par un modèle de 0.5B.
- Q9.7 : un objet typé se lit par attributs et se valide, alors qu'un texte demande un découpage fragile.
- Q9.8 : Pydantic convertit si possible (`"3"` donne `3`), sinon lève une `ValidationError`.
