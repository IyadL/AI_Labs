# TP5 — Contexte d'exécution et état : donner de la mémoire et des données à un agent, avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Jusqu'ici, la seule information qu'un agent possède, ce sont les **messages** de la conversation. Mais une vraie application a besoin de plus :

- savoir **qui** parle (nom, langue, préférences de l'utilisateur) ;
- **retenir** des informations pendant la conversation (« mon nom est Sara ») ;
- le faire **sans tout réécrire dans les messages**.

LangChain propose deux mécanismes pour cela :

- le **contexte d'exécution** (*runtime context*) : des données fournies **au moment de l'appel**, que l'agent peut lire mais pas modifier ;
- l'**état** (*state*) : des données **stockées par l'agent** pendant une conversation, que l'agent peut lire **et modifier**.

Comme dans les TP précédents, les modèles sont des modèles open source de Hugging Face exécutés sur votre machine. Rappel du TP2 : avec un modèle local, l'appel d'outil automatique de `create_agent` ne fonctionne pas (`tool_calls` reste vide). Plusieurs mécanismes de ce TP sont normalement pilotés par des outils. Vous verrez ce qui ne marche pas, et vous utiliserez des alternatives qui marchent avec un petit modèle : les **middlewares** et les fonctions de lecture et d'écriture de l'état.

### Contexte et état : la différence

| | Contexte d'exécution (*context*) | État (*state*) |
|---|---|---|
| Qui le fournit ? | Vous, à chaque appel de l'agent | L'agent (et vous, au premier appel) |
| Peut-il changer pendant la conversation ? | Non : lecture seule | Oui : l'agent peut le modifier |
| Est-il conservé d'un appel à l'autre ? | Non : il faut le redonner à chaque appel | Oui, si on utilise un *checkpointer* et le même `thread_id` |
| Exemple | Le nom de l'utilisateur connecté, sa langue | La couleur préférée annoncée par l'utilisateur pendant la conversation |
| Où le déclare-t-on ? | `context_schema=` | `state_schema=` |

Règle simple : si l'information **vient de l'application** et ne change pas, c'est du **contexte**. Si elle **naît pendant la conversation** et peut évoluer, c'est de l'**état**.

### Définitions

**C'est quoi une dataclass ?** Une `dataclass` est une classe Python qui sert à regrouper des valeurs, avec des valeurs par défaut, sans écrire de code répétitif. Exemple : `ColourContext` regroupe deux couleurs.

```python
from dataclasses import dataclass

@dataclass
class Point:
    x: int = 0
    y: int = 0

p = Point(x=3)     # p.x vaut 3, p.y vaut 0 (valeur par défaut)
```

**C'est quoi un `ToolRuntime` ?** Dans un outil, un paramètre de type `ToolRuntime` est rempli automatiquement par LangChain au moment où l'outil est exécuté par l'agent. Il donne accès au contexte (`runtime.context`), à l'état (`runtime.state`) et à l'identifiant de l'appel d'outil (`runtime.tool_call_id`). Le modèle ne le voit pas : ce n'est pas un argument qu'il doit remplir.

**C'est quoi un *checkpointer* ?** C'est un composant qui **sauvegarde l'état** de l'agent après chaque étape. `InMemorySaver` le garde en mémoire vive (perdu à l'arrêt du notebook). Chaque conversation est identifiée par un `thread_id` : même `thread_id`, même état ; autre `thread_id`, état séparé.

**C'est quoi un *middleware* ?** C'est un morceau de code qui s'exécute **autour** de l'appel au modèle, et qui peut modifier ce qu'on lui envoie. Ici, on l'utilise pour fabriquer le *system prompt* à partir du contexte ou de l'état, avant chaque appel au modèle.

**C'est quoi une `Command` ?** C'est la valeur qu'un outil renvoie quand il veut **modifier l'état** (au lieu de renvoyer simplement du texte). Elle contient un dictionnaire `update` avec les nouvelles valeurs.

### Objectifs

À la fin du TP, vous saurez :

1. Expliquer la différence entre contexte d'exécution et état.
2. Définir un contexte avec `context_schema` et le fournir à l'appel avec `context=`.
3. Définir un état personnalisé avec `state_schema`, le conserver avec un checkpointer et un `thread_id`.
4. Lire le contexte et l'état avec un middleware, et lire ou écrire l'état depuis votre code.
5. Expliquer pourquoi les outils qui écrivent dans l'état demandent un modèle capable d'appeler des outils.

### Organisation du TP

| Partie | Thème |
|---|---|
| 0 | Préparation de l'environnement, du token et du modèle |
| 1 | Le contexte d'exécution (lecture seule) |
| 2 | L'état (lecture et écriture) |
| 3 | Contexte et état ensemble |
| 4 | Bilan |

### Schéma d'ensemble

```
appel de l'agent : messages + context (lecture seule) + thread_id
---
état de la conversation (state), sauvegardé par le checkpointer
---
middleware : fabrique le system prompt à partir du contexte et de l'état
---
modèle local
---
réponse
```

### Modèles utilisés

- Modèle principal : `Qwen/Qwen2.5-0.5B-Instruct`. Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct`, plus fiable pour suivre une consigne.

Vérifiez sur le Hub que ces noms existent encore avant le TP. Les noms exacts des classes de middleware (`dynamic_prompt`, `ModelRequest`) dépendent de votre version de LangChain.

---

## Partie 0 — Préparation

### Q0.1 — Installer les bibliothèques

```
pip install langchain langchain-huggingface langgraph transformers torch accelerate
```

Indication : utilisez le même environnement virtuel que pour les TP précédents.

Résultat attendu : `pip list` affiche `langchain` et `langgraph`.

### Q0.2 — Renseigner le token

Écrivez votre token Hugging Face directement dans la première cellule du notebook. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : votre token Hugging Face
os.environ["HF_TOKEN"] = HF_TOKEN
```

Indication : c'est le même token que dans les TP précédents.

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Charger le modèle

```python
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = HuggingFacePipeline.from_model_id(
    model_id=...,                 # TODO : utiliser MODEL_ID
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 128,
        "return_full_text": False,
        "do_sample": False,       # réponses reproductibles
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(model)` affiche `ChatHuggingFace`.

---

## Partie 1 — Le contexte d'exécution

**Objectif.** Fournir à l'agent des données **au moment de l'appel**, sans les écrire dans le message de l'utilisateur.

**Notions utilisées :**

- **`context_schema`** : classe (ici une `dataclass`) qui décrit la forme du contexte. On la donne à `create_agent`.
- **`context=`** : argument de `agent.invoke(...)` qui contient une instance de cette classe, avec les valeurs de l'appel en cours.
- **Lecture seule** : l'agent peut lire le contexte, jamais le modifier.

**Démarche.**

1. Définir le contexte.
2. Constater que, sans accès au contexte, le modèle ne connaît pas la réponse.
3. Lire le contexte avec un middleware.
4. Changer le contexte à l'appel.

### Q1.1 — Définir le contexte

Créez une `dataclass` `ColourContext` avec deux champs de type `str` : `favourite_colour` (par défaut `"blue"`) et `least_favourite_colour` (par défaut `"yellow"`).

```python
from dataclasses import dataclass

@dataclass
class ColourContext:
    favourite_colour: str = ...            # TODO : "blue"
    least_favourite_colour: str = ...      # TODO : "yellow"

context = ColourContext()
print(context)
```

Indication : un champ de `dataclass` s'écrit `nom: type = valeur_par_défaut`.

Résultat attendu : `ColourContext(favourite_colour='blue', least_favourite_colour='yellow')`.

### Q1.2 — Un agent qui ne lit pas le contexte

Créez un agent avec ce `context_schema`, puis demandez « What is my favourite colour? » en fournissant le contexte.

```python
from langchain.agents import create_agent
from langchain.messages import HumanMessage

agent = create_agent(
    model=...,                     # TODO : la variable model
    context_schema=...,            # TODO : la classe ColourContext
)

response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favourite colour?")]},
    context=ColourContext(),
)
print(response["messages"][-1].content)
```

Question : le modèle connaît-il la couleur ? Pourquoi ?

Indication : fournir un contexte à l'appel ne suffit pas : le contexte n'est lu que si quelque chose (un outil ou un middleware) va le chercher.

Résultat attendu : le modèle ne connaît pas la couleur (il répond qu'il ne sait pas, ou il invente). Le contexte est disponible pour l'agent, mais personne ne l'a lu.

### Q1.3 — Lire le contexte avec un outil (observation)

Avec un modèle capable d'appeler des outils, on lit le contexte dans un outil grâce à `ToolRuntime`. Lisez ce code, exécutez-le, et observez le résultat.

```python
from langchain.tools import tool, ToolRuntime

@tool
def get_favourite_colour(runtime: ToolRuntime[ColourContext]) -> str:
    """Get the favourite colour of the user"""
    return runtime.context.favourite_colour

agent_tool = create_agent(
    model=model,
    tools=[get_favourite_colour],
    context_schema=ColourContext,
)

response = agent_tool.invoke(
    {"messages": [HumanMessage(content="What is my favourite colour?")]},
    context=ColourContext(),
)
print(response["messages"][-1].content)
print(response["messages"][-1].tool_calls)
```

Question : l'outil est-il appelé ? Pourquoi, d'après le TP2 ?

Indication : regardez `tool_calls`, et rappelez-vous que le modèle local n'émet pas de demandes d'outil exploitables par `create_agent`.

Résultat attendu : `tool_calls` est vide et l'outil n'est pas appelé. Le code de l'outil est correct, mais le petit modèle local ne le déclenche pas.

### Q1.4 — Lire le contexte avec un middleware

Le middleware `dynamic_prompt` fabrique le *system prompt* avant chaque appel au modèle. Il peut donc y écrire les valeurs du contexte, sans passer par un outil.

```python
from langchain.agents.middleware import dynamic_prompt, ModelRequest

@dynamic_prompt
def colour_prompt(request: ModelRequest) -> str:
    """
    Fabrique le system prompt à partir du contexte.

    Args:
        request: ModelRequest, requête en cours (contient request.runtime.context)

    Returns:
        str, system prompt
    """
    ctx = request.runtime.context
    return (
        "You are a helpful assistant. "
        f"The user's favourite colour is {...}. "          # TODO : ctx.favourite_colour
        f"The user's least favourite colour is {...}. "    # TODO : ctx.least_favourite_colour
        "Answer in one short sentence."
    )

agent = create_agent(
    model=model,
    middleware=[colour_prompt],
    context_schema=ColourContext,
)

response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favourite colour?")]},
    context=ColourContext(),
)
print(response["messages"][-1].content)
```

Indication : le contexte est dans `request.runtime.context`, c'est une instance de `ColourContext`.

Résultat attendu : la réponse contient `blue`.

### Q1.5 — Changer le contexte à l'appel

Reposez la même question en changeant seulement le contexte, avec `favourite_colour="green"`. Puis posez « What is my least favourite colour? » avec le contexte par défaut.

```python
response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favourite colour?")]},
    context=...,                    # TODO : ColourContext avec favourite_colour="green"
)
print(response["messages"][-1].content)

response = agent.invoke(
    {"messages": [HumanMessage(content="What is my least favourite colour?")]},
    context=ColourContext(),
)
print(response["messages"][-1].content)
```

Question : qu'est-ce qui a changé entre les deux premiers appels ? Le message de l'utilisateur ?

Indication : le message est identique. Seul l'argument `context=` est différent.

Résultat attendu : la première réponse contient `green`, la seconde contient `yellow`. Le message n'a pas changé : c'est le contexte qui donne la réponse. Le même agent peut ainsi servir plusieurs utilisateurs.

### Q1.6 — Le contexte est-il retenu ?

Posez la question « What is my favourite colour? » **sans** fournir de contexte (sans `context=`). Que se passe-t-il ?

```python
response = agent.invoke(
    {"messages": [HumanMessage(content="What is my favourite colour?")]}
)
print(response["messages"][-1].content)
```

Indication : le middleware lit `request.runtime.context`. Que contient-il si on ne fournit rien ?

Résultat attendu : une erreur (par exemple `AttributeError`, car le contexte est vide) ou une réponse sans couleur. Conclusion : le contexte n'est **pas conservé** d'un appel à l'autre, il faut le fournir à chaque appel.

---

## Partie 2 — L'état

**Objectif.** Faire retenir une information à l'agent pendant une conversation, grâce à l'état et à un checkpointer.

**Notions utilisées :**

- **`AgentState`** : état de base d'un agent, qui contient la liste des messages. On en hérite pour ajouter ses propres champs.
- **`state_schema`** : l'état personnalisé qu'on donne à `create_agent`.
- **`checkpointer`** et **`thread_id`** : voir les définitions de l'introduction.
- **`agent.get_state(config)`** et **`agent.update_state(config, valeurs)`** : lire et modifier l'état d'une conversation depuis votre code.

**Démarche.**

1. Définir un état personnalisé.
2. Fournir une valeur initiale et constater qu'elle est conservée.
3. Constater qu'une autre conversation a un autre état.
4. Essayer d'écrire dans l'état avec un outil, et constater la limite.
5. Écrire dans l'état depuis votre code.

### Q2.1 — Définir l'état et l'agent

Créez un état `CustomState` qui hérite d'`AgentState` et ajoute le champ `favourite_colour` (une chaîne), puis un agent avec un checkpointer.

```python
from langchain.agents import AgentState
from langgraph.checkpoint.memory import InMemorySaver

class CustomState(AgentState):
    favourite_colour: ...          # TODO : le type str

agent = create_agent(
    model=model,
    checkpointer=...,              # TODO : InMemorySaver()
    state_schema=...,              # TODO : CustomState
)
```

Indication : `InMemorySaver()` se crée sans argument.

Résultat attendu : pas d'erreur.

### Q2.2 — Fournir une valeur initiale

Appelez l'agent avec un message « Hello, how are you? », une valeur initiale `favourite_colour="green"` et le `thread_id` `"10"`. Affichez ensuite l'état.

```python
config = {"configurable": {"thread_id": "10"}}

response = agent.invoke(
    {
        "messages": [HumanMessage(content="Hello, how are you?")],
        "favourite_colour": ...,        # TODO : "green"
    },
    config,
)
print(response["favourite_colour"])
print(response.keys())
```

Indication : la valeur initiale se donne dans le même dictionnaire que les messages.

Résultat attendu : `green`, et les clés de `response` contiennent `messages` et `favourite_colour`.

### Q2.3 — L'état est-il conservé ?

Faites un deuxième appel sur le même `thread_id`, **sans** redonner la couleur, puis affichez l'état. Faites ensuite un appel sur un autre `thread_id`.

```python
response = agent.invoke(
    {"messages": [HumanMessage(content="Nice weather today!")]},
    config,
)
print(response["favourite_colour"])
print(len(response["messages"]))

config_other = {"configurable": {"thread_id": "11"}}
response_other = agent.invoke(
    {"messages": [HumanMessage(content="Nice weather today!")]},
    config_other,
)
print(response_other.get("favourite_colour"))
```

Question : pourquoi la couleur est-elle encore là dans le premier cas, et absente dans le second ?

Indication : `.get(...)` renvoie `None` si la clé n'existe pas. Comparez les deux `thread_id`.

Résultat attendu : `green` pour le premier appel, avec 4 messages (2 échanges) ; `None` pour le second. L'état est conservé par `thread_id` grâce au checkpointer.

### Q2.4 — Lire l'état depuis votre code

Lisez l'état du `thread_id` `"10"` avec `get_state`.

```python
snapshot = agent.get_state(...)           # TODO : config
print(snapshot.values["favourite_colour"])
print(len(snapshot.values["messages"]))
```

Indication : `get_state` prend le dictionnaire `config` (avec le `thread_id`). Les valeurs de l'état sont dans `snapshot.values`.

Résultat attendu : `green`, et le même nombre de messages qu'à la Q2.3.

### Q2.5 — Écrire dans l'état avec un outil (observation)

Avec un modèle qui appelle des outils, l'agent écrit dans l'état en appelant un outil qui renvoie une `Command`. Lisez ce code, exécutez-le avec un nouveau `thread_id`, et observez.

```python
from langgraph.types import Command
from langchain.messages import ToolMessage

@tool
def update_favourite_colour(favourite_colour: str, runtime: ToolRuntime) -> Command:
    """Update the favourite colour of the user in the state once they've revealed it."""
    return Command(update={
        "favourite_colour": favourite_colour,
        "messages": [ToolMessage("Successfully updated favourite colour",
                                 tool_call_id=runtime.tool_call_id)],
    })

agent_write = create_agent(
    model=model,
    tools=[update_favourite_colour],
    checkpointer=InMemorySaver(),
    state_schema=CustomState,
)

config_write = {"configurable": {"thread_id": "20"}}
response = agent_write.invoke(
    {"messages": [HumanMessage(content="My favourite colour is green")]},
    config_write,
)
print(response.get("favourite_colour"))
```

Question : l'état a-t-il été mis à jour ? Pourquoi ?

Indication : même cause qu'à la Q1.3. Regardez aussi `response["messages"][-1].tool_calls`.

Résultat attendu : `None` : l'outil n'a pas été appelé, donc l'état n'a pas été modifié. Avec un modèle capable d'appeler des outils, on obtiendrait `green`.

### Q2.6 — Écrire dans l'état depuis votre code

Faute d'appel d'outil, c'est votre code qui écrit la valeur, avec `update_state`. Écrivez `"green"` dans l'état du `thread_id` `"20"`, puis relisez-le.

```python
agent_write.update_state(..., {"favourite_colour": ...})     # TODO : config_write, "green"

snapshot = agent_write.get_state(config_write)
print(snapshot.values["favourite_colour"])
```

Indication : `update_state(config, valeurs)` prend la config de la conversation, puis un dictionnaire des champs à modifier.

Résultat attendu : `green`.

---

## Partie 3 — Contexte et état ensemble

**Objectif.** Faire répondre l'agent à partir de l'état, avec un middleware, puis choisir entre contexte et état.

### Q3.1 — Lire l'état avec un middleware

Écrivez un middleware qui met la couleur de l'état dans le *system prompt*, puis demandez « What's my favourite colour? » sur le `thread_id` `"20"`.

```python
@dynamic_prompt
def state_prompt(request: ModelRequest) -> str:
    """
    Fabrique le system prompt à partir de l'état.

    Args:
        request: ModelRequest, requête en cours (contient request.state)

    Returns:
        str, system prompt
    """
    colour = request.state.get("favourite_colour", "unknown")
    return (
        "You are a helpful assistant. "
        f"The user's favourite colour is {colour}. "
        "Answer in one short sentence."
    )

agent_read = create_agent(
    model=model,
    middleware=[...],               # TODO : state_prompt
    checkpointer=InMemorySaver(),
    state_schema=CustomState,
)

agent_read.update_state(config_write, {"favourite_colour": "green"})
response = agent_read.invoke(
    {"messages": [HumanMessage(content="What's my favourite colour?")]},
    config_write,
)
print(response["messages"][-1].content)
```

Indication : l'état est dans `request.state`, qui se lit comme un dictionnaire. `.get(clé, valeur_par_défaut)` évite une erreur quand la clé manque.

Résultat attendu : la réponse contient `green`.

### Q3.2 — Choisir entre contexte et état

Pour chaque information ci-dessous, dites si elle doit être placée dans le **contexte** ou dans l'**état**, et expliquez pourquoi en une phrase.

1. Le nom de l'utilisateur connecté à l'application.
2. Le plat que l'utilisateur vient de dire qu'il n'aime pas, pendant la conversation.
3. La langue de l'interface choisie par l'application.
4. Le nombre de questions déjà posées dans la conversation.

Indication : posez-vous deux questions : « qui fournit l'information ? » et « peut-elle changer pendant la conversation ? ».

Résultat attendu : 1 contexte ; 2 état ; 3 contexte ; 4 état.

### Q3.3 — Question ouverte : forcer la réponse « purple »

Faites en sorte que l'agent réponde « purple » à la question « What is my favourite colour? », **sans** écrire « purple » dans le message de l'utilisateur. Faites-le deux fois : une fois avec le **contexte**, une fois avec l'**état**.

```python
print(...)     # TODO : votre appel avec le contexte
print(...)     # TODO : votre appel avec l'état
```

Rédigez une réponse courte qui indique :

1. ce que vous avez fourni, et à quel endroit de l'appel ;
2. si la réponse est obtenue à chaque exécution, et avec quel modèle ;
3. ce qui change si vous posez la même question dans un nouvel appel, sans redonner la valeur.

Indication : pour le contexte, changez la valeur à l'appel (Q1.5). Pour l'état, utilisez la valeur initiale (Q2.2) ou `update_state` (Q2.6). Pensez que l'agent doit disposer d'un middleware qui lit cette information.

Résultat attendu : les deux réponses contiennent « purple ». Pour le troisième point : le contexte disparaît si on ne le redonne pas, alors que l'état reste disponible tant qu'on utilise le même `thread_id`.

---

## Partie 4 — Bilan

### Q4.1 — Tableau récapitulatif

Complétez le tableau d'après vos observations.

| Mécanisme | Lecture | Écriture | Conservé entre deux appels ? | Fonctionne avec Qwen 0.5B ? |
|---|---|---|---|---|
| Contexte lu par un outil | ... | ... | ... | ... |
| Contexte lu par un middleware | ... | ... | ... | ... |
| État écrit par un outil | ... | ... | ... | ... |
| État écrit avec `update_state` | ... | ... | ... | ... |

Indication : remplissez la dernière colonne avec oui ou non, d'après vos essais.

Résultat attendu : contexte par outil : lecture, pas d'écriture, non conservé, non ; contexte par middleware : lecture, pas d'écriture, non conservé, oui ; état par outil : lecture et écriture, conservé, non ; état avec `update_state` : lecture et écriture, conservé, oui.

### Q4.2 — Conclure

Résumez ce que vous avez appris : la différence entre contexte et état, le rôle du checkpointer et du `thread_id`, et la limite d'un petit modèle avec les outils. Proposez un exemple d'application où vous utiliseriez les deux.

Indication : citez au moins une différence entre contexte et état.

Résultat attendu : une conclusion écrite d'une dizaine de lignes.

---

## Pour aller plus loin

- Ajouter un champ `name` au contexte, et saluer l'utilisateur par son nom.
- Ajouter un compteur de questions dans l'état, mis à jour par votre code après chaque appel.
- Remplacer Qwen 0.5B par `Qwen/Qwen2.5-1.5B-Instruct` et comparer la fiabilité des réponses.
- Reprendre la boucle d'agent manuelle du TP2 et y brancher un contexte et un état.

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `@dataclass` | Décorateur qui transforme une classe en conteneur de valeurs. | `@dataclass class ColourContext: ...` |
| `context_schema` | Classe qui décrit la forme du contexte, donnée à `create_agent`. | `create_agent(model=model, context_schema=ColourContext)` |
| `context=` | Contexte d'un appel, passé à `invoke`. | `agent.invoke({...}, context=ColourContext())` |
| `AgentState` | État de base d'un agent, qui contient les messages. | `class CustomState(AgentState): ...` |
| `state_schema` | Classe qui décrit l'état personnalisé. | `create_agent(model=model, state_schema=CustomState)` |
| `InMemorySaver()` | Checkpointer qui garde l'état en mémoire vive. | `checkpointer=InMemorySaver()` |
| `thread_id` | Identifiant d'une conversation. | `{"configurable": {"thread_id": "10"}}` |
| `ToolRuntime` | Accès, dans un outil, au contexte, à l'état et à l'identifiant d'appel. | `runtime.context.favourite_colour` |
| `Command(update=...)` | Valeur renvoyée par un outil pour modifier l'état. | `Command(update={"favourite_colour": "green"})` |
| `@dynamic_prompt` | Middleware qui fabrique le system prompt avant chaque appel au modèle. | `@dynamic_prompt def colour_prompt(request): ...` |
| `agent.get_state(config)` | Lit l'état d'une conversation. | `agent.get_state(config).values` |
| `agent.update_state(config, valeurs)` | Écrit dans l'état d'une conversation. | `agent.update_state(config, {"favourite_colour": "green"})` |
| `dict.get(clé, défaut)` | Lit une clé sans erreur si elle manque. | `response.get("favourite_colour")` |

