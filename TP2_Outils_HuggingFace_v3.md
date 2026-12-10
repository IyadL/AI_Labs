# TP2 — Outils (tools) et recherche web pour un agent, avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Un modèle de langage seul est un générateur de texte. Il ne sait ni calculer de façon fiable, ni consulter Internet, ni connaître ce qui s'est passé après la fin de son entraînement. Pour qu'il soit réellement utile dans une application, on lui donne des **outils** : des fonctions Python qu'il peut demander d'exécuter (calculatrice, recherche web, base de données, API...). Un modèle qui sait utiliser des outils devient un **agent**.

Ce TP prolonge le TP1. Vous partirez d'un agent sans outil pour constater ses limites, puis vous apprendrez à définir des outils avec LangChain, y compris un outil de recherche web avec DuckDuckGo. Vous verrez ensuite que l'appel d'outil automatique ne fonctionne pas avec un modèle Hugging Face exécuté en local, et vous écrirez vous-même la boucle d'un petit agent pour comprendre ce qui se passe réellement.

Comme dans le TP1, les modèles sont des modèles open source de Hugging Face exécutés sur votre machine : gratuit et sans envoi de données à un service de modèles. La recherche web passe par la bibliothèque `ddgs`, qui interroge DuckDuckGo sans compte ni clé d'API. Un petit modèle (0,5 milliard de paramètres) suit mal les consignes complexes. Cette faiblesse est utile : elle rend visible le mécanisme de l'appel d'outil, que les gros modèles commerciaux cachent.

### Objectifs

À la fin du TP, vous saurez :

1. Expliquer pourquoi un modèle seul est limité (connaissances figées, hallucinations).
2. Définir un outil avec le décorateur `@tool` et comprendre le rôle du nom, de la description et des types.
3. Appeler un outil directement, sans modèle.
4. Écrire un outil de recherche web avec `ddgs`.
5. Décrire le cycle d'un appel d'outil : message utilisateur, demande d'outil, exécution, résultat, réponse finale.
6. Expliquer pourquoi l'appel d'outil automatique échoue avec un modèle local, et écrire la boucle d'agent à la main : analyse de la demande d'outil, exécution et renvoi du résultat au modèle.
7. Évaluer les limites d'un petit modèle pour l'appel d'outil.

### Organisation du TP

| Partie | Thème |
|---|---|
| 0 | Préparation de l'environnement, du token et du modèle |
| 1 | Les limites d'un modèle sans outil |
| 2 | Définir un outil |
| 3 | Un outil de recherche web avec DuckDuckGo |
| 4 | Donner les outils à un agent LangChain |
| 5 | Écrire la boucle d'agent à la main |
| 6 | Mini-projet de synthèse |

Chaque partie commence par un objectif, des définitions et une démarche. Elle se découpe ensuite en questions courtes. Chaque question comporte :

- une phrase qui explique ce qu'on cherche ;
- un bloc de code, souvent avec des `# TODO` à compléter, quand la question demande du code ;
- une **Indication**, qui vous met sur la voie sans donner la solution ;
- un **Résultat attendu**, qui vous permet de vérifier votre travail vous-même.

Les questions qui demandent une réponse écrite se traitent dans une cellule Markdown du notebook.

### Vocabulaire commun

| Terme | Définition simple |
|---|---|
| LLM | Programme qui prédit le texte le plus probable après un texte donné. |
| Outil (tool) | Fonction Python que l'on décrit au modèle, et que le programme exécute à sa demande. |
| Agent | Modèle entouré d'un programme qui gère les messages et peut exécuter des outils. |
| Appel d'outil (tool call) | Demande, écrite par le modèle, d'exécuter un outil avec certains arguments. |
| Connaissances figées (knowledge cutoff) | Date après laquelle le modèle n'a rien appris. |
| Hallucination | Réponse plausible mais inventée. |
| Wrapper | Classe qui entoure un autre objet pour lui donner une interface plus simple ou standard. |

### Schéma d'ensemble

```
question de l'utilisateur
---
modèle : répond directement OU demande un outil (nom + arguments)
---
programme : exécute l'outil (calcul, recherche web...)
---
résultat de l'outil renvoyé au modèle
---
modèle : réponse finale en langage naturel
```

### Modèles utilisés

- Modèle principal : `Qwen/Qwen2.5-0.5B-Instruct` (le plus léger).
- Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct`. Il respecte mieux les formats demandés, ce qui aide pour la Partie 5. Il suffit de changer `MODEL_ID`.

Vérifiez sur le Hub que ces noms existent encore avant le TP.

---

## Partie 0 — Préparation

Cette partie réutilise la mise en place du TP1 (token Hugging Face et chargement du modèle) et ajoute la bibliothèque de recherche web.

**Définitions.**

- Token Hugging Face : clé personnelle qui prouve que vous avez un compte. Elle sert à télécharger les modèles.
- `ddgs` : bibliothèque Python qui interroge le moteur de recherche DuckDuckGo. Elle ne demande ni compte ni clé d'API.

**Démarche.** Installer les paquets, écrire le token dans la première cellule du notebook, charger le modèle.

### Q0.1 — Installer les bibliothèques

Installez les paquets du TP1, plus `ddgs`.

```
pip install langchain langchain-huggingface transformers torch accelerate pydantic ddgs
```

Indication : utilisez le même environnement virtuel que pour le TP1.

Résultat attendu : `pip list` affiche `ddgs` en plus des paquets du TP1.

### Q0.2 — Renseigner le token

Écrivez votre token Hugging Face directement dans la première cellule du notebook. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : votre token Hugging Face
os.environ["HF_TOKEN"] = HF_TOKEN     # les bibliothèques HF lisent cette variable
```

Indication : `os.environ` est le dictionnaire des variables d'environnement du processus. C'est le même token que dans le TP1.

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Charger le modèle

Chargez le modèle comme dans le TP1. `llm` est le pipeline (texte vers texte) et `model` est le wrapper de chat (messages vers `AIMessage`).

```python
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = HuggingFacePipeline.from_model_id(
    model_id=...,                 # TODO : utiliser MODEL_ID
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,    # longueur maximale de la réponse, en tokens
        "return_full_text": False,
        "do_sample": False,       # réponses reproductibles, utile pour les outils
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(model)` affiche `ChatHuggingFace`.

---

## Partie 1 — Les limites d'un modèle sans outil

**Objectif.** Constater, sur un exemple, ce qu'un modèle seul ne sait pas faire, pour comprendre pourquoi on lui ajoute des outils.

**Définitions.**

- Connaissances figées : le modèle a été entraîné sur des textes jusqu'à une certaine date. Il ignore tout ce qui est arrivé ensuite.
- Hallucination : quand le modèle ne sait pas, il produit quand même une réponse plausible, au lieu de dire qu'il ne sait pas.
- Agent sans outil : agent créé avec `create_agent(model=model)`, comme dans le TP1.

**Démarche.** Créer un agent sans outil, lui poser une question sur ses propres connaissances, puis une question d'actualité, et analyser les réponses.

### Q1.1 — Créer un agent sans outil

Importez `create_agent` et créez un agent avec votre modèle.

```python
from langchain.agents import create_agent

agent = ...   # TODO : create_agent(model=model)
```

Indication : `model` est l'objet `ChatHuggingFace`, pas une chaîne de caractères.

Résultat attendu : pas d'erreur.

### Q1.2 — Interroger les connaissances du modèle

Posez la question « How up to date is your training knowledge? » et affichez la réponse.

```python
from langchain.messages import HumanMessage

question = HumanMessage(content="How up to date is your training knowledge?")

response = ...   # TODO : agent.invoke({"messages": [question]})
# TODO : afficher le texte du dernier message
```

Indication : le texte de la réponse est dans `response["messages"][-1].content`.

Résultat attendu : une réponse qui évoque une date limite de connaissances, ou qui esquive la question.

### Q1.3 — Poser une question d'actualité

Posez la question « Who is the current prime minister of Morocco? ». Vérifiez la réponse avec une recherche web faite à la main dans votre navigateur. Le modèle a-t-il raison ?

```python
question = HumanMessage(content="Who is the current prime minister of Morocco?")

# TODO : invoquer l'agent et afficher le texte de la réponse
```

Indication : un modèle sans outil répond avec ce qu'il a appris, même si c'est dépassé.

Résultat attendu : une réponse souvent fausse, périmée ou imprécise, donnée avec assurance.

### Q1.4 — Analyser

Commentez : connaissances figées, hallucination ou les deux ? Quelle solution proposeriez-vous pour répondre correctement à ce type de question ?

Indication : le modèle ne peut pas consulter Internet, mais votre programme le peut.

Résultat attendu : un commentaire argumenté, qui conclut sur l'intérêt d'un outil de recherche.

---

## Partie 2 — Définir un outil

**Objectif.** Apprendre à transformer une fonction Python en outil que LangChain sait décrire à un modèle.

**Définitions.**

- Outil (tool) : fonction Python enregistrée avec une description, afin qu'un modèle sache quand et comment l'utiliser.
- Décorateur : ligne commençant par `@`, placée au-dessus d'une fonction, qui la transforme. `@tool` en fait un outil LangChain.
- Docstring : texte entre triples guillemets, placé juste sous la ligne `def`. LangChain s'en sert comme description de l'outil, lue par le modèle.
- Annotations de type : `x: float` et `-> float` indiquent le type des arguments et du résultat. LangChain s'en sert pour décrire les arguments au modèle.
- Schéma d'arguments : description des arguments que l'outil accepte (noms, types).

**Démarche.**

1. Écrire un outil simple (racine carrée).
2. Inspecter ce que LangChain a retenu : nom, description, arguments.
3. Appeler l'outil directement.
4. Tester d'autres façons de nommer et de décrire l'outil.

### Q2.1 — Écrire l'outil `square_root`

Écrivez un outil qui calcule la racine carrée d'un nombre.

```python
from langchain.tools import tool

@tool
def square_root(x: float) -> float:
    """..."""        # TODO : description courte de l'outil, en anglais
    return ...       # TODO : la racine carrée de x
```

Indication : la racine carrée de `x` s'écrit `x ** 0.5`.

Résultat attendu : pas d'erreur. `square_root` n'est plus une simple fonction, mais un objet outil.

### Q2.2 — Inspecter l'outil

Affichez le type de l'outil, son nom, sa description et ses arguments.

```python
print(type(square_root))
print(square_root.name)
# TODO : afficher square_root.description et square_root.args
```

Indication : ces trois attributs (`name`, `description`, `args`) sont exactement ce que LangChain transmettra au modèle.

Résultat attendu : le nom est `square_root`. La description est votre docstring. `args` décrit un argument `x` de type nombre.

### Q2.3 — Appeler l'outil directement

Calculez la racine carrée de 467 en appelant l'outil, sans passer par un modèle.

```python
result = ...   # TODO : appeler l'outil avec x = 467
print(result)
```

Indication : un outil s'appelle avec `.invoke(...)` et un dictionnaire dont les clés sont les noms des arguments : `{"x": 467}`.

Résultat attendu : environ `21.61`.

### Q2.4 — Choisir le nom de l'outil

Le nom d'un outil est par défaut celui de la fonction. On peut le choisir avec `@tool("nom")`. Réécrivez la fonction sous le nom Python `tool1`, mais avec le nom d'outil `square_root`.

```python
@tool("square_root")
def tool1(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

print(tool1.name)       # TODO : que s'affiche-t-il ?
```

Questions :

1. Quel nom le modèle voit-il : `tool1` ou `square_root` ?
2. Imaginez que vous renommez ensuite la variable `tool1` en `racine` dans votre code. Le comportement du modèle change-t-il ? Pourquoi ?
3. Donnez une raison d'utiliser un nom d'outil différent du nom de la fonction Python.

Indication : le modèle ne voit jamais votre code Python. Il reçoit seulement le nom d'outil, la description et les arguments, sous forme de texte.

Résultat attendu : `tool1.name` affiche `square_root`. Les trois réponses tiennent en une phrase chacune : le modèle voit `square_root` ; renommer la variable ne change rien pour lui ; on peut ainsi garder un nom Python technique ou court, et donner au modèle un nom clair.

### Q2.5 — Description explicite

Une description peut aussi être passée en argument, ce qui rend la docstring inutile. Réécrivez `tool1` avec `@tool("square_root", description="...")`, sans docstring.

```python
@tool("square_root", description="...")   # TODO : décrire l'outil
def tool1(x: float) -> float:
    return x ** 0.5

result = ...   # TODO : appeler tool1 avec x = 467
```

Indication : le résultat doit être le même qu'à la Q2.3.

Résultat attendu : `tool1.description` affiche votre description, et le calcul donne `21.61` environ.

### Q2.6 — Pourquoi la description compte

Question : si vous écriviez la description « does stuff » et supprimiez les annotations de type, que pourrait faire le modèle ? Pourquoi une bonne description et des types précis sont-ils importants ?

Indication : le modèle décide d'utiliser un outil en lisant seulement sa description.

Résultat attendu : une explication de 1 à 2 phrases.

### Q2.7 — Écrire un second outil

Écrivez un outil `square` qui calcule le carré d'un nombre.

```python
@tool
def square(x: float) -> float:
    """..."""      # TODO
    return ...     # TODO

print(square.invoke({"x": 12}))
```

Indication : le carré de `x` s'écrit `x ** 2`.

Résultat attendu : `144` (ou `144.0`).

---

## Partie 3 — Un outil de recherche web avec DuckDuckGo

**Objectif.** Écrire un outil qui permet à un modèle d'accéder à des informations récentes.

**Définitions.**

- Recherche web : requête envoyée à un moteur de recherche, qui renvoie une liste de pages (titre, adresse, extrait).
- `DDGS` : classe du paquet `ddgs`. `DDGS().text(requête, max_results=n)` lance une recherche DuckDuckGo et renvoie une liste de dictionnaires, un par page trouvée.
- Extrait : court résumé du contenu de la page, renvoyé par le moteur de recherche.
- Contexte : texte que le modèle reçoit. Un petit modèle a une fenêtre de contexte limitée, donc il faut garder les résultats courts.

**Démarche.**

1. Tester la recherche seule.
2. Observer la structure du résultat.
3. L'envelopper dans un outil `web_search`.
4. Appeler l'outil et contrôler la taille du résultat.

### Q3.1 — Tester la recherche seule

Lancez une recherche sur la question d'actualité de la Partie 1. Stockez le résultat dans `results` et affichez son type et sa longueur.

```python
from ddgs import DDGS

results = ...   # TODO : lancer la recherche "Who is the current prime minister of Morocco?"
                #        avec 3 résultats au maximum
print(type(results))
# TODO : afficher la longueur de results
```

Indication : la méthode s'appelle `DDGS().text(...)`. Elle prend la requête en premier argument, et `max_results=3` limite le nombre de résultats. `len(...)` donne la longueur d'une liste.

Résultat attendu : `results` est une liste de 3 éléments. Si l'appel échoue (limite de requêtes ou erreur réseau), attendez quelques secondes et recommencez.

### Q3.2 — Lire la structure du résultat

Répondez aux questions suivantes en affichant les valeurs correspondantes :

1. Quels champs a chaque résultat ?
2. Quel est le titre du premier résultat ?
3. Quels sont les 200 premiers caractères de son extrait ?

```python
first = results[0]
# TODO : afficher les clés de first
# TODO : afficher le titre de first
# TODO : afficher les 200 premiers caractères de l'extrait de first
```

Indication : chaque résultat est un dictionnaire, donc `.keys()` donne ses clés. Les champs habituels sont `title`, `href` et `body` (l'extrait). `texte[:200]` garde les 200 premiers caractères d'un texte.

Résultat attendu : les clés `title`, `href` et `body`, puis un titre et un extrait lisibles.

### Q3.3 — Écrire l'outil `web_search`

Transformez la recherche en outil. Il prend une requête et renvoie un texte court : une ligne par résultat, avec le titre et le début de l'extrait.

```python
@tool
def web_search(query: str) -> str:
    """..."""                            # TODO : description de l'outil, en anglais
    results = ...                        # TODO : DDGS().text(query, max_results=3)
    lines = [f"- {r['title']}: {r['body'][:300]}" for r in results]
    return "\n".join(lines)
```

Les deux dernières lignes sont fournies. `[... for r in results]` construit une liste, une ligne de texte par résultat. `r['body'][:300]` garde 300 caractères au plus. `"\n".join(lines)` colle les lignes en un seul texte, séparées par des retours à la ligne.

Indication : l'outil ne renvoie qu'un seul texte, pour que le modèle le lise facilement.

Résultat attendu : pas d'erreur. `web_search` est un objet outil, comme `square_root`.

### Q3.4 — Appeler l'outil

Appelez l'outil sur la question d'actualité et affichez le résultat. La réponse à la question apparaît-elle dans le texte ?

```python
result = ...   # TODO : appeler web_search avec la requête
print(result)
```

Indication : un outil s'appelle avec `.invoke(...)`. Cet outil a un seul argument, donc `.invoke` accepte directement la chaîne de caractères de la requête, ou le dictionnaire `{"query": "..."}`.

Résultat attendu : quelques lignes de texte issues de pages web récentes, dans lesquelles vous pouvez lire le nom du Premier ministre.

### Q3.5 — Mesurer la taille en tokens

Pourquoi limite-t-on le nombre de résultats et la longueur des extraits ? Mesurez la taille de `result` en tokens. Puis mesurez celle d'une variante qui garde l'extrait complet de chaque résultat.

```python
tokenizer = llm.pipeline.tokenizer

nb_court = ...   # TODO : nombre de tokens de result
# TODO : construire full_text avec l'extrait complet (sans [:300]) de chaque résultat
nb_long = ...    # TODO : nombre de tokens de full_text
print(nb_court, nb_long)
```

Indication : `len(tokenizer.encode(texte))` donne le nombre de tokens d'un texte. Pour `full_text`, réutilisez `results` de la Q3.1.

Résultat attendu : quelques centaines de tokens pour la version courte, plus pour la version complète. Un petit modèle supporte mal de longs contextes.

---

## Partie 4 — Donner les outils à un agent LangChain

**Objectif.** Observer le cycle d'appel d'outil tel que LangChain le prévoit, et constater qu'il ne fonctionne pas avec un modèle Hugging Face exécuté en local.

**Définitions.**

- Appel d'outil natif (tool calling) : le modèle ne renvoie pas du texte mais une demande structurée « utilise l'outil X avec les arguments Y ». Elle se trouve dans l'attribut `tool_calls` de l'`AIMessage`.
- `ToolMessage` : message qui contient le résultat d'un outil, renvoyé au modèle.
- Cycle attendu, avec les messages de la conversation :
  1. `HumanMessage` : la question.
  2. `AIMessage` avec `tool_calls` : la demande d'outil.
  3. `ToolMessage` : le résultat de l'outil.
  4. `AIMessage` : la réponse finale.
- `tools=[...]` : argument de `create_agent` qui donne la liste des outils.

**Limite connue.** Avec `ChatHuggingFace` appliqué à un `HuggingFacePipeline` (modèle local), LangChain ne transmet pas les outils au modèle et ne lit pas les demandes d'outil écrites dans le texte. L'attribut `tool_calls` reste donc vide : c'est une limite de l'intégration, pas une erreur de votre code. Cette partie vous la fait constater. La Partie 5 la contourne.

**Démarche.**

1. Créer un agent avec un outil et un system prompt.
2. L'invoquer et examiner tous les messages.
3. Chercher les `tool_calls`.
4. Expliquer ce qu'on observe.

### Q4.1 — Créer l'agent avec un outil

Créez un agent qui reçoit l'outil `square_root` et le system prompt « You are an arithmetic wizard. Use your tools to calculate the square root and square of any number. ».

Les trois arguments de `create_agent` :

- `model` : le modèle de chat, c'est-à-dire la variable `model` de la Q0.3 (l'objet `ChatHuggingFace`), pas `llm` et pas une chaîne de caractères.
- `tools` : une **liste** d'outils, c'est-à-dire des objets créés avec `@tool` dans la Partie 2. On écrit leurs noms de variable, sans parenthèses et sans guillemets : `[square_root]`. Si vous avez gardé `tool1` à la Q2.5, vous pouvez aussi utiliser `[tool1]`.
- `system_prompt` : une chaîne de caractères qui donne le rôle et la consigne.

```python
agent = create_agent(
    model=...,                # TODO : la variable model
    tools=[...],              # TODO : une liste contenant l'outil square_root
    system_prompt="You are an arithmetic wizard. Use your tools to calculate the square root and square of any number.",
)
```

Indication : une liste avec plusieurs outils s'écrirait `tools=[square_root, square]`.

Résultat attendu : l'agent est créé sans erreur.

### Q4.2 — Invoquer l'agent

Posez la question « What is the square root of 467? » et affichez la réponse.

```python
question = HumanMessage(content="What is the square root of 467?")

response = ...   # TODO : agent.invoke({"messages": [question]})
print(response["messages"][-1].content)
```

Indication : même code que dans la Partie 1.

Résultat attendu : une réponse où le modèle calcule lui-même, en détaillant des étapes, et se trompe très probablement. La valeur exacte est environ 21.61.

### Q4.3 — Examiner tous les messages

Affichez la liste complète des messages avec `pprint`. Combien y en a-t-il ? De quels types ?

```python
from pprint import pprint

# TODO : pprint(response["messages"])
```

Indication : avec un appel d'outil réussi, on attend 4 messages (voir le cycle plus haut).

Résultat attendu : 2 messages seulement : un `HumanMessage` et un `AIMessage`. Aucun `ToolMessage`.

### Q4.4 — Chercher les appels d'outil

Affichez l'attribut `tool_calls` du dernier message de la liste.

```python
print(response["messages"][-1].tool_calls)
```

Indication : `tool_calls` est une liste. Elle est vide si le modèle n'a demandé aucun outil.

Résultat attendu : une liste vide `[]`. L'agent n'a appelé aucun outil.

### Q4.5 — Expliquer le comportement

Le modèle a calculé lui-même la racine carrée au lieu d'utiliser l'outil, et il s'est trompé. Pourquoi, alors que vous lui avez donné l'outil ? Appuyez-vous sur la « Limite connue » ci-dessus et sur ce que le modèle a reçu comme prompt.

Indication : pour utiliser un outil, le modèle doit d'abord savoir qu'il existe (la description doit figurer dans son prompt), puis écrire une demande que le programme sait lire.

Résultat attendu : une explication en 3 à 4 phrases : (1) avec un pipeline local, la liste des outils n'est pas transmise au modèle, qui ne sait donc pas que `square_root` existe ; (2) même s'il écrivait une demande d'outil, LangChain ne la convertirait pas en `tool_calls` ; (3) sans outil, le modèle ne peut qu'estimer, et un petit modèle calcule mal.

---

## Partie 5 — Écrire la boucle d'agent à la main

**Objectif.** Comprendre ce qu'est réellement un agent : un modèle qui écrit du texte, et un programme qui lit ce texte, exécute l'outil, puis redonne le résultat au modèle. Cette partie est nécessaire pour obtenir un agent qui utilise réellement des outils avec un modèle local gratuit.

**Définitions.**

- Format JSON : texte structuré avec des clés et des valeurs, par exemple `{"tool": "square_root", "args": {"x": 81}}`. Python le lit avec `json.loads`.
- Analyse (parsing) : transformer un texte en objet Python.
- Boucle d'agent : répéter « demander au modèle, exécuter l'outil demandé, renvoyer le résultat » jusqu'à ce que le modèle réponde en texte normal.
- `max_steps` : nombre maximal de tours de boucle, pour éviter une boucle infinie.
- Expression régulière (`re`) : outil Python pour chercher un motif dans un texte. Ici, on cherche la partie entre accolades.

**Démarche.**

1. Rédiger un system prompt qui décrit les outils et le format de demande.
2. Écrire la fonction qui analyse la réponse du modèle.
3. Écrire la fonction qui exécute l'outil demandé.
4. Assembler la boucle.
5. Tester, puis analyser les échecs.

### Q5.1 — Décrire les outils au modèle

Construisez un dictionnaire `TOOLS` (nom vers outil) et un texte qui décrit chaque outil à partir de ses attributs LangChain.

```python
TOOLS = {
    "square_root": ...,   # TODO : l'outil square_root de la Q2.1
    "square": ...,        # TODO : l'outil square de la Q2.7
    "web_search": ...,    # TODO : l'outil web_search de la Q3.3
}

tools_description = "\n".join(
    f"- {t.name}: {t.description} Arguments: {t.args}"
    for t in TOOLS.values()
)
print(tools_description)
```

Indication : les valeurs du dictionnaire sont les objets outils (sans parenthèses). Les attributs `name`, `description` et `args` viennent de la Q2.2.

Résultat attendu : une ligne par outil, avec son nom, sa description et ses arguments.

### Q5.2 — Rédiger le system prompt

Écrivez un system prompt qui indique au modèle comment demander un outil. Il doit contenir :

1. la liste des outils (`tools_description`) ;
2. la règle : pour utiliser un outil, répondre uniquement avec un objet JSON `{"tool": "<nom>", "args": {...}}`, sans autre texte ;
3. la règle : sinon, répondre normalement en texte ;
4. un exemple (few-shot) de demande d'outil.

```python
system_prompt = f"""
You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.

Example:
User: What is the square root of 81?
Assistant: {{"tool": "square_root", "args": {{"x": 81}}}}
"""
```

Question : pourquoi les accolades sont-elles doublées (`{{` et `}}`) dans ce texte ?

Indication : dans une f-string, `{{` et `}}` produisent des accolades littérales.

Résultat attendu : `print(system_prompt)` affiche un prompt avec des accolades simples dans l'exemple JSON.

### Q5.3 — Analyser la réponse du modèle

Écrivez `parse_tool_call(text)`. Elle cherche un objet JSON dans le texte, le lit, et renvoie le dictionnaire s'il contient les clés `tool` et `args`. Sinon, elle renvoie `None`.

```python
import json
import re

def parse_tool_call(text):
    """
    Cherche une demande d'outil dans le texte écrit par le modèle.

    Args:
        text: str, réponse du modèle

    Returns:
        dict de la forme {"tool": str, "args": dict}, ou None si aucune demande valide
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)   # texte entre la première { et la dernière }
    if not match:
        return None
    # TODO : lire match.group(0) avec json.loads, dans un try/except json.JSONDecodeError
    # TODO : renvoyer le dictionnaire s'il contient "tool" et "args", sinon None
    ...
```

Indication : `re.DOTALL` permet à `.` de couvrir aussi les retours à la ligne. En cas de JSON invalide, `json.loads` lève `json.JSONDecodeError`.

Résultat attendu : `parse_tool_call('{"tool": "square", "args": {"x": 3}}')` renvoie le dictionnaire. `parse_tool_call("Hello")` renvoie `None`.

### Q5.4 — Exécuter l'outil demandé

Écrivez `run_tool(call)`. Elle trouve l'outil dans `TOOLS` et l'exécute avec les arguments demandés. Si l'outil n'existe pas ou si l'appel échoue, elle renvoie un message d'erreur sous forme de texte au lieu de planter.

```python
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
        # TODO : appeler TOOLS[name].invoke(call["args"]) et renvoyer le résultat en str
        ...
    except Exception as e:
        return f"Error: {e}"
```

Indication : `str(...)` convertit le résultat (un nombre, par exemple) en texte.

Résultat attendu : `run_tool({"tool": "square", "args": {"x": 3}})` renvoie `"9.0"` ou `"9"`. Un nom d'outil inconnu renvoie un message d'erreur.

### Q5.5 — Assembler la boucle d'agent

Écrivez `run_agent(question, max_steps=3)`. À chaque tour, elle envoie les messages au modèle, regarde si la réponse contient une demande d'outil, exécute l'outil et renvoie le résultat au modèle. Elle s'arrête quand la réponse est du texte normal, ou après `max_steps` tours.

```python
from langchain.messages import SystemMessage, HumanMessage, AIMessage

def run_agent(question, max_steps=3):
    """
    Boucle d'agent écrite à la main.

    Args:
        question: str, question de l'utilisateur
        max_steps: int, nombre maximal de tours

    Returns:
        str, réponse finale
    """
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    for step in range(max_steps):
        text = model.invoke(messages).content
        print(f"[tour {step}] modèle : {text}")
        call = parse_tool_call(text)
        if call is None:
            return text                       # réponse normale : fin de la boucle
        result = run_tool(call)
        print(f"[tour {step}] outil {call['tool']} : {result}")
        # TODO : ajouter à messages un AIMessage(text), puis un HumanMessage qui contient
        #        le résultat de l'outil et demande de répondre à la question avec ce résultat
        ...
    return "Stopped: max_steps reached"
```

Indication : le résultat d'un outil est renvoyé sous la forme d'un message, par exemple `HumanMessage(content=f"Tool result: {result}. Now answer the user's question.")`. Avec un modèle d'API, on utiliserait un `ToolMessage`, mais un petit modèle local gère mieux un message utilisateur.

Résultat attendu : la fonction s'exécute et affiche les tours de boucle.

### Q5.6 — Tester avec la racine carrée

Testez `run_agent("What is the square root of 467?")`. Comparez avec la valeur exacte calculée en Python.

```python
answer = run_agent("What is the square root of 467?")
print(answer)
print(467 ** 0.5)
```

Indication : suivez les messages « [tour ...] » pour voir quel outil le modèle a demandé et avec quels arguments.

Résultat attendu : le modèle demande `square_root` avec `x = 467`, l'outil renvoie environ 21.61, et la réponse finale mentionne ce nombre. Si le modèle se trompe de format ou d'outil, c'est une observation à analyser en Q5.8.

### Q5.7 — Tester avec la recherche web

Testez la question d'actualité de la Partie 1.

```python
answer = run_agent("Who is the current prime minister of Morocco?")
print(answer)
```

Indication : vérifiez la réponse avec le résultat de recherche affiché dans le tour de l'outil.

Résultat attendu : le modèle demande `web_search` avec une requête, l'outil renvoie quelques lignes, et la réponse finale s'appuie sur ces lignes. Comparez avec la réponse de la Q1.3.

### Q5.8 — Analyser les échecs

Testez 5 questions variées : un calcul, une question d'actualité, une question qui n'a pas besoin d'outil (par exemple « Say hello »), un calcul avec le carré, et une question ambiguë. Pour chacune, notez si le modèle a choisi le bon outil, avec les bons arguments, et dans le bon format.

```python
tests = [
    "What is the square root of 625?",
    "What is the square of 13?",
    "Say hello in French.",
    "Who is the current prime minister of Morocco?",
    "What is the square root of the number of days in a week?",
]
for t in tests:
    print("=== ", t)
    # TODO : appeler run_agent(t) et noter votre jugement
```

Question : quels types d'erreurs observez-vous (JSON invalide, mauvais outil, arguments faux, outil appelé alors qu'il est inutile) ? Lesquels sont gérés par votre code, lesquels ne le sont pas ?

Indication : mettez les résultats dans un tableau avec les colonnes « bon outil », « bons arguments », « format valide ».

Résultat attendu : un tableau de 5 lignes et un commentaire sur les erreurs observées.

### Q5.9 — Ajouter des protections

Améliorez `run_agent` pour qu'elle résiste aux erreurs courantes : si la réponse ressemble à une demande d'outil mais que le JSON est invalide, redemandez au modèle de respecter le format, une fois.

```python
# TODO : modifier run_agent pour détecter une réponse qui contient "{" mais dont
#        parse_tool_call renvoie None, et ajouter un message qui rappelle le format
#        JSON attendu, avant de refaire un tour.
```

Indication : testez si `"{"` est dans `text` et si `parse_tool_call(text)` renvoie `None`.

Résultat attendu : une version de `run_agent` plus robuste, accompagnée d'un court commentaire sur ce qui est amélioré et ce qui reste fragile.

### Q5.10 — Comparer avec l'appel d'outil natif

Question : en quoi votre boucle ressemble-t-elle à ce que fait `create_agent` avec un modèle d'API (OpenAI, par exemple) ? En quoi est-elle moins fiable ? Pourquoi les modèles d'API sont-ils meilleurs pour cela ?

Indication : ces modèles sont entraînés spécifiquement pour produire des demandes d'outil valides, et l'API renvoie directement un `tool_calls` structuré.

Résultat attendu : une explication de 3 à 4 phrases.

---

## Partie 6 — Mini-projet de synthèse

**Objectif.** Ajouter un outil de votre choix à l'agent et évaluer l'ensemble.

**Démarche.** Choisir un outil utile, l'ajouter à `TOOLS` et au prompt, puis tester trois cas : sans outil, avec un outil de calcul, avec la recherche web.

### Q6.1 — Écrire un nouvel outil

Choisissez un outil simple et utile, par exemple `celsius_to_fahrenheit`, `current_date` (sans argument) ou `word_count`. Écrivez-le avec `@tool`, avec une description claire et des types.

```python
@tool
def celsius_to_fahrenheit(c: float) -> float:
    """..."""      # TODO
    return ...     # TODO

print(celsius_to_fahrenheit.invoke({"c": 100}))
```

Indication : la formule est `c * 9 / 5 + 32`. Si votre outil n'a pas d'argument, vérifiez ce que `.args` affiche.

Résultat attendu : `212.0` pour l'exemple.

### Q6.2 — Mettre à jour l'agent

Ajoutez l'outil à `TOOLS`, régénérez `tools_description` et `system_prompt`.

```python
TOOLS["celsius_to_fahrenheit"] = ...   # TODO

tools_description = ...   # TODO : même code que la Q5.1
system_prompt = ...       # TODO : même code que la Q5.2
```

Indication : le prompt est une f-string, il doit être recalculé après toute modification de `tools_description`.

Résultat attendu : le prompt affiché liste maintenant 4 outils.

### Q6.3 — Tester trois cas

Testez une question sans outil, une question qui utilise votre nouvel outil, et une question qui utilise la recherche web.

```python
for q in [
    "...",   # TODO : question sans outil
    "...",   # TODO : question pour votre nouvel outil
    "...",   # TODO : question d'actualité
]:
    print("===", q)
    print(run_agent(q))
```

Indication : adaptez les questions à vos outils.

Résultat attendu : trois exécutions, avec le détail des tours et la réponse finale.

### Q6.4 — Conclure

Résumez ce que vous avez appris sur les outils et les agents. Comparez un agent avec un petit modèle local et un agent avec un modèle d'API (fiabilité, coût, confidentialité, vitesse).

Indication : citez au moins un cas où le petit modèle a mal choisi un outil ou mal écrit sa demande.

Résultat attendu : une conclusion écrite.

---

## Pour aller plus loin

- Remplacer Qwen 0.5B par `Qwen/Qwen2.5-1.5B-Instruct` et comparer la fiabilité des demandes d'outil.
- Remplacer `ddgs` par un service de recherche à clé d'API (par exemple Tavily, qui propose une offre gratuite) et comparer la qualité des résultats.
- Utiliser un modèle accessible par API, qui gère l'appel d'outil natif avec `create_agent(model=..., tools=[...])`, et comparer avec votre boucle.

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `@tool` | Décorateur qui transforme une fonction en outil LangChain. | `@tool` au-dessus de `def f(x: float) -> float:` |
| `@tool("nom", description="...")` | Variante qui fixe le nom et la description de l'outil. | `@tool("square_root", description="Racine carrée")` |
| `outil.name`, `.description`, `.args` | Nom, description et schéma d'arguments vus par le modèle. | `square_root.args` |
| `outil.invoke(...)` | Exécute l'outil avec ses arguments. | `square_root.invoke({"x": 467})` |
| `create_agent(model=..., tools=[...], system_prompt=...)` | Construit un agent avec outils et consigne. | `create_agent(model=model, tools=[square_root])` |
| `AIMessage.tool_calls` | Liste des demandes d'outil écrites par le modèle. | `response["messages"][-1].tool_calls` |
| `ToolMessage` | Message qui contient le résultat d'un outil. | `ToolMessage(content="9", tool_call_id="...")` |
| `DDGS().text(q, max_results=n)` | Recherche DuckDuckGo, renvoie une liste de dictionnaires (`title`, `href`, `body`). | `DDGS().text("Paris", max_results=3)` |
| `json.loads(texte)` | Convertit un texte JSON en dictionnaire Python. | `json.loads('{"a": 1}')` |
| `re.search(motif, texte, re.DOTALL)` | Cherche un motif dans un texte, retours à la ligne inclus. | `re.search(r"\{.*\}", texte, re.DOTALL)` |
| `tokenizer.encode(texte)` | Découpe un texte en tokens et renvoie leurs identifiants. | `len(tokenizer.encode("Hello"))` |
| `pprint(x)` | Affiche un objet complexe de façon lisible. | `pprint(response["messages"])` |

---

# Correction

Les sorties d'un modèle varient d'une exécution à l'autre : les « résultats attendus » sont qualitatifs et n'ont pas été validés par exécution. Les noms de champs renvoyés par `ddgs` (`title`, `href`, `body`) sont à vérifier avec votre version du paquet.

```python
# ---------- Partie 0 ----------
import os
HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"
os.environ["HF_TOKEN"] = HF_TOKEN

from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_ID, task="text-generation",
    pipeline_kwargs={"max_new_tokens": 256, "return_full_text": False, "do_sample": False},
)
model = ChatHuggingFace(llm=llm)

# ---------- Partie 1 ----------
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage

agent = create_agent(model=model)
q1 = HumanMessage(content="How up to date is your training knowledge?")
print(agent.invoke({"messages": [q1]})["messages"][-1].content)
q2 = HumanMessage(content="Who is the current prime minister of Morocco?")
print(agent.invoke({"messages": [q2]})["messages"][-1].content)

# ---------- Partie 2 ----------
from langchain.tools import tool

@tool
def square_root(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5

print(type(square_root), square_root.name, square_root.description, square_root.args)
print(square_root.invoke({"x": 467}))

@tool("square_root")
def tool1(x: float) -> float:
    """Calculate the square root of a number"""
    return x ** 0.5
print(tool1.name)

@tool("square_root", description="Calculate the square root of a number")
def tool1(x: float) -> float:
    return x ** 0.5
print(tool1.description, tool1.invoke({"x": 467}))

@tool
def square(x: float) -> float:
    """Calculate the square of a number"""
    return x ** 2
print(square.invoke({"x": 12}))

# ---------- Partie 3 ----------
from ddgs import DDGS

results = DDGS().text("Who is the current prime minister of Morocco?", max_results=3)
print(type(results), len(results))

first = results[0]
print(first.keys())
print(first["title"])
print(first["body"][:200])

@tool
def web_search(query: str) -> str:
    """Search the web for information"""
    results = DDGS().text(query, max_results=3)
    lines = [f"- {r['title']}: {r['body'][:300]}" for r in results]
    return "\n".join(lines)

result = web_search.invoke("Who is the current prime minister of Morocco?")
print(result)

tokenizer = llm.pipeline.tokenizer
nb_court = len(tokenizer.encode(result))
full_text = "\n".join(f"- {r['title']}: {r['body']}" for r in results)
nb_long = len(tokenizer.encode(full_text))
print(nb_court, nb_long)

# ---------- Partie 4 ----------
from pprint import pprint

agent = create_agent(
    model=model,
    tools=[square_root],
    system_prompt="You are an arithmetic wizard. Use your tools to calculate the square root and square of any number.",
)
question = HumanMessage(content="What is the square root of 467?")
response = agent.invoke({"messages": [question]})
print(response["messages"][-1].content)
pprint(response["messages"])
print(response["messages"][-1].tool_calls)     # [] avec un pipeline local

# ---------- Partie 5 ----------
import json
import re

TOOLS = {"square_root": square_root, "square": square, "web_search": web_search}

tools_description = "\n".join(
    f"- {t.name}: {t.description} Arguments: {t.args}" for t in TOOLS.values()
)

system_prompt = f"""
You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.

Example:
User: What is the square root of 81?
Assistant: {{"tool": "square_root", "args": {{"x": 81}}}}
"""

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

def run_agent(question, max_steps=3):
    """
    Boucle d'agent écrite à la main.

    Args:
        question: str, question de l'utilisateur
        max_steps: int, nombre maximal de tours

    Returns:
        str, réponse finale
    """
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    format_reminded = False
    for step in range(max_steps):
        text = model.invoke(messages).content
        print(f"[tour {step}] modèle : {text}")
        call = parse_tool_call(text)
        if call is None:
            if "{" in text and not format_reminded:       # protection (Q5.9)
                format_reminded = True
                messages.append(AIMessage(content=text))
                messages.append(HumanMessage(
                    content='Invalid format. Answer ONLY with {"tool": "<name>", "args": {...}}.'))
                continue
            return text
        result = run_tool(call)
        print(f"[tour {step}] outil {call['tool']} : {result}")
        messages.append(AIMessage(content=text))
        messages.append(HumanMessage(
            content=f"Tool result: {result}. Now answer the user's question."))
    return "Stopped: max_steps reached"

print(run_agent("What is the square root of 467?"), 467 ** 0.5)
print(run_agent("Who is the current prime minister of Morocco?"))

tests = [
    "What is the square root of 625?",
    "What is the square of 13?",
    "Say hello in French.",
    "Who is the current prime minister of Morocco?",
    "What is the square root of the number of days in a week?",
]
for t in tests:
    print("=== ", t)
    print(run_agent(t))

# ---------- Partie 6 ----------
@tool
def celsius_to_fahrenheit(c: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit"""
    return c * 9 / 5 + 32

print(celsius_to_fahrenheit.invoke({"c": 100}))

TOOLS["celsius_to_fahrenheit"] = celsius_to_fahrenheit
tools_description = "\n".join(
    f"- {t.name}: {t.description} Arguments: {t.args}" for t in TOOLS.values()
)
system_prompt = f"""
You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.

Example:
User: What is the square root of 81?
Assistant: {{"tool": "square_root", "args": {{"x": 81}}}}
"""

for q in ["Say hello in French.",
          "Convert 37 degrees Celsius to Fahrenheit.",
          "Who is the current prime minister of Morocco?"]:
    print("===", q)
    print(run_agent(q))
```

**Réponses aux questions de compréhension (notes enseignant).**

- Q1.3 et Q1.4 : un modèle sans outil répond avec des connaissances figées et peut halluciner. La solution est un outil de recherche web, exécuté par le programme.
- Q2.4 : le modèle voit le nom d'outil `square_root`, pas le nom de la variable Python. Renommer la variable ne change rien pour lui. Un nom d'outil explicite peut différer d'un nom Python court ou technique.
- Q2.6 : une description vague ou des types absents rendent les appels imprécis (mauvais outil, arguments faux). Le modèle décide uniquement d'après la description.
- Q3.5 : un petit modèle a une fenêtre de contexte limitée et se perd avec des textes longs. Limiter les résultats réduit le coût et améliore la fiabilité.
- Q4.3 à Q4.5 : avec `ChatHuggingFace` sur un `HuggingFacePipeline`, `tool_calls` reste vide : les outils ne sont pas transmis au modèle et les demandes écrites en texte ne sont pas converties. Le modèle calcule donc seul, et un petit modèle calcule mal.
- Q5.2 : dans une f-string, `{{` et `}}` produisent des accolades littérales. Sans cela, Python chercherait une variable.
- Q5.8 : erreurs typiques : JSON invalide, outil inexistant, arguments faux, outil appelé sans nécessité, réponse finale qui ignore le résultat. Le code gère le JSON invalide et l'outil inconnu. Il ne gère pas les mauvais choix d'outil ni les arguments faux de bon type.
- Q5.10 : la boucle est celle d'un agent d'API (demande, exécution, résultat, réponse). Elle est moins fiable parce qu'elle repose sur du texte que le petit modèle peut mal écrire. Les modèles d'API sont entraînés pour les appels d'outil et renvoient un `tool_calls` structuré.
