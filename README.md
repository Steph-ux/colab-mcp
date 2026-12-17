# colab-mcp

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

Serveur MCP (Model Context Protocol) donnant le contrôle complet de Google Colab : allocation de runtimes CPU/GPU/TPU, exécution Python et shell, fichiers distants, notebooks `.ipynb`, gestion du kernel et montage Google Drive.

Il s'appuie sur le protocole officiel du CLI Google Colab (`/tun/m/*`, proxy runtime, WebSocket Jupyter) et sur un client OAuth installed-app public — aucune automatisation navigateur, aucun scraping.

## Fonctionnalités

**48 outils MCP**, tous asynchrones, avec retour normalisé `{"ok": true|false, ...}` et code d'erreur typé (`code`).

### Authentification (6)
| Outil | Description |
|---|---|
| `colab_auth_status` | Compte, scopes, expiration du token, login en attente ; `probe=true` vérifie le token en live. |
| `colab_auth_login` | Démarre le consentement OAuth (`method="loopback"` ouvre un serveur local, `method="remote"` renvoie une URL + code à recoller). |
| `colab_auth_poll` / `colab_auth_wait` | Suit l'aboutissement d'un login en cours. |
| `colab_auth_complete` | Termine un login `remote` avec le code d'autorisation. |
| `colab_auth_logout` | Supprime le token stocké. |

### Runtimes (9)
| Outil | Description |
|---|---|
| `colab_accelerators` | Catalogue des accélérateurs (CPU, T4, L4, G4, A100, H100, V5E1, V6E1) et notes. |
| `colab_runtime_assign` | Alloue une VM (`accelerator`, `high_mem`, `name`, `reuse_existing`, `set_default`). |
| `colab_runtime_list` | Liste les sessions et resynchronise l'état avec le backend Colab. |
| `colab_runtime_status` | Détail d'une session (endpoint, token, kernel, URL notebook). |
| `colab_runtime_set_default` | Définit la session utilisée quand `session` est omis. |
| `colab_runtime_stop` | Libère une session (ou toutes). |
| `colab_runtime_keepalive` | Rafraîchit le token et exécute `pass` dans le kernel. |
| `colab_runtime_usage` | Solde/consommation CCU, GPU/TPU éligibles, quota gratuit. |
| `colab_runtime_notebook_url` | URL web Colab pour ouvrir la VM dans le navigateur. |

### Exécution (10)
| Outil | Description |
|---|---|
| `colab_execute` | Exécute du Python dans le kernel (stdout/stderr, `result`, `display_data`, images, erreurs typées). |
| `colab_execute_async` | Lance une exécution en arrière-plan et retourne un `job_id`. |
| `colab_execution_status` / `colab_execution_wait` | Inspection incrémentale / attente bloquante d'un job. |
| `colab_executions_list` | Liste les jobs asynchrones conservés en mémoire. |
| `colab_shell` | Commande shell (stdout/stderr/exit_code), avec timeout. |
| `colab_system_info` | Python, CPU, RAM, disque, GPU, hostname. |
| `colab_gpu_info` | Détail `nvidia-smi` (modèle, mémoire, utilisation, température, driver). |
| `colab_pip_install` / `colab_pip_list` | Installation `%pip` (noms validés) et liste des paquets. |

### Kernel (5)
| Outil | Description |
|---|---|
| `colab_interrupt` | SIGINT Jupyter sur l'exécution en cours. |
| `colab_restart_kernel` | Redémarre le kernel (le namespace est perdu, la session reste). |
| `colab_kernel_info` | Modèle kernel courant et liste des kernels du runtime. |
| `colab_execute` / `colab_shell` couvrent le reste du cycle de vie. |

### Fichiers (10)
`colab_fs_ls`, `colab_fs_read`, `colab_fs_write` (utf-8 ou base64, création auto des parents), `colab_fs_upload`, `colab_fs_download`, `colab_fs_delete`, `colab_fs_mkdir`, `colab_fs_move` (copie + suppression, Jupyter n'ayant pas d'endpoint rename), `colab_fs_exists`, `colab_fs_glob` (`**` récursif).

### Notebooks (8)
`colab_notebook_create`, `colab_notebook_read`, `colab_notebook_add_cell`, `colab_notebook_edit_cell`, `colab_notebook_delete_cell`, `colab_notebook_move_cell`, `colab_notebook_export` (script `.py`), `colab_notebook_run` (exécute les cellules sur la session Colab et réinjecte les sorties dans le `.ipynb`).

### Google Drive (2)
`colab_drive_mount` monte `/content/drive` en propageant les credentials OAuth du compte (flux `credentials-propagation` officiel). La propagation a lieu **avant** la cellule : les credentials sont poussés sur le serveur de métadonnées de la VM, puis `drive.mount()` monte immédiatement sans redemander d'authentification au kernel.

L'outil ouvre le navigateur et **attend l'approbation dans le même appel** (`wait_seconds`, défaut 240 s) en gardant la VM vivante (heartbeat kernel toutes les `COLAB_MCP_DRIVE_KEEPALIVE` secondes — Colab recycle les runtimes silencieux). Déroulé :

1. `GET` du token de propagation puis **un seul** `POST dryrun=true` qui renvoie l'URL de consentement. Un `dryrun=true` supplémentaire régénère le ticket et **annule l'approbation en cours** : il n'est donc jamais répété.
2. Polling `POST dryrun=false` avec le même token : HTTP 400 tant que le consentement n'est pas accordé, HTTP 200 dès que les credentials sont propagés.
3. Montage de `/content/drive`.

Retourne `status="auth_required"` + `auth_url` si le délai expire. Le ticket est alors **mémorisé** : approuvez le lien puis rappelez l'outil dans les 15 min (`COLAB_MCP_DRIVE_CONSENT_TTL`) — la propagation reprend avec ce même ticket (`propagation.resumed = true`) au lieu d'en régénérer un qui annulerait votre approbation. `colab_drive_status` vérifie l'état du montage. Un hook `colab_request` reste installé en secours si le kernel redemande des credentials expirés.

## Installation

```powershell
git clone https://github.com/Steph-ux/colab-mcp.git
cd colab-mcp
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Sous Linux/macOS : `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"`.

Prérequis : Python 3.12+.

## Authentification OAuth

Le serveur embarque le client OAuth public officiel de Colab (`oauth_client.json`) et demande les scopes `openid`, `email`, `profile`, `cloud-platform`, `colaboratory`, `drive.file`.

1. Appelez `colab_auth_login(method="loopback")` : un navigateur s'ouvre, le code est capturé automatiquement sur `127.0.0.1`.
2. En environnement distant sans navigateur, `method="remote"` renvoie une URL ; après consentement, le code affiché se passe à `colab_auth_complete(code=...)`.
3. Le token est stocké dans `~/.config/colab-mcp/oauth_token.json` (Windows : `C:\Users\<user>\.config\colab-mcp\`). Le refresh token renouvelle automatiquement l'accès.
4. `colab_auth_status(probe=true)` confirme le compte et la validité du token.

`COLAB_MCP_AUTH=adc` permet d'utiliser Application Default Credentials à la place du flux OAuth maison.

Le login en cours est persisté dans `~/.config/colab-mcp/pending_login.json` (verifier PKCE + `redirect_uri` + URL d'autorisation, aucun token) pendant `COLAB_MCP_PENDING_LOGIN_TTL` secondes (600 par défaut), et supprimé dès que le login aboutit, est annulé ou expire. Un redémarrage du serveur entre `colab_auth_login(method="remote")` et `colab_auth_complete(code=...)` ne perd donc plus le `code_verifier` ; la reprise est signalée par `resumed: true` dans `colab_auth_status`. Sur POSIX le fichier est en `0600` ; sous Windows il hérite des ACL du profil utilisateur (comme `oauth_token.json`).

## Robustesse des runtimes

Colab arrête les kernels inactifs (et les tue sur OOM) **sans fermer le websocket** : un client naïf attend alors le timeout complet avant d'échouer. Le serveur sonde `GET /api/kernels/<id>` toutes les 10 s de silence, signale la disparition en quelques secondes, jette le runtime mort et rejoue la cellule une seule fois sur un kernel neuf — uniquement si le kernel n'avait encore rien reçu, donc sans risque de doubler un effet de bord. La réponse porte alors `kernel_restarted: true` : les variables des cellules précédentes ont disparu. Un socket fermé est détecté immédiatement (`is_alive()`), sans attendre.

## Configuration

Toutes les options passent par des variables d'environnement :

| Variable | Défaut | Rôle |
|---|---|---|
| `COLAB_MCP_CONFIG_DIR` | `~/.config/colab-mcp` | Dossier token/sessions/settings. |
| `COLAB_MCP_AUTH` | `oauth2` | `oauth2` ou `adc`. |
| `COLAB_MCP_PENDING_LOGIN_TTL` | `600` | Durée pendant laquelle un login en cours reste reprenable après redémarrage (s). |
| `COLAB_MCP_DOMAIN` | `https://colab.research.google.com` | Domaine backend Colab. |
| `COLAB_MCP_PUBLIC_API` | `0` | `1` pour forcer l'API publique `colaboratory.googleapis.com`. |
| `COLAB_MCP_REQUEST_TIMEOUT` | `120` | Timeout HTTP standard (s). |
| `COLAB_MCP_ASSIGN_TIMEOUT` | `240` | Timeout de la requête d'allocation (s). |
| `COLAB_MCP_ASSIGN_RETRIES` | `3` | Nombre de retries sur 502/503/504. |
| `COLAB_MCP_ASSIGN_BACKOFF` | `5` | Backoff initial (doublé à chaque tentative). |
| `COLAB_MCP_KERNEL_TIMEOUT` | `300` | Timeout d'inactivité du kernel (s). |
| `COLAB_MCP_DRIVE_WAIT` | `240` | Attente max du consentement Drive dans `colab_drive_mount` (s). |
| `COLAB_MCP_DRIVE_POLL` | `3` | Intervalle de polling `dryrun=false` pendant l'attente du consentement (s). |
| `COLAB_MCP_DRIVE_KEEPALIVE` | `45` | Intervalle du heartbeat kernel qui empêche Colab de recycler la VM pendant l'attente (s). |
| `COLAB_MCP_DRIVE_CONSENT_TTL` | `900` | Durée pendant laquelle un ticket `auth_required` reste réutilisable au rappel suivant (s). |
| `COLAB_MCP_DRIVE_NO_BROWSER` | `0` | `1` pour ne pas ouvrir automatiquement le navigateur. |
| `COLAB_MCP_MAX_JOBS` | `200` | Jobs asynchrones conservés en mémoire. |
| `COLAB_MCP_MAX_OUTPUT_CHARS` | `200000` | Taille max des sorties texte retournées. |
| `COLAB_MCP_CLIENT_AGENT` | `colab-cli` | Header `X-Colab-Client-Agent`. |

### Enregistrement dans opencode

```json
"mcp": {
  "colab-mcp": {
    "type": "local",
    "command": [
      "D:\\Steph\\script\\colab-mcp\\.venv\\Scripts\\python.exe",
      "-m",
      "colab_mcp"
    ],
    "cwd": "D:\\Steph\\script\\colab-mcp",
    "environment": { "PYTHONUNBUFFERED": "1" },
    "enabled": true
  }
}
```

Le serveur parle MCP stdio. En ligne de commande :

```powershell
.\.venv\Scripts\python.exe -m colab_mcp --list-tools
.\.venv\Scripts\python.exe -m colab_mcp --version
.\.venv\Scripts\python.exe -m colab_mcp --log-level DEBUG
```

## Utilisation

Depuis un client MCP :

```text
colab_auth_status()
colab_runtime_assign(name="dev", accelerator="T4")
colab_execute(session="dev", code="import torch; print(torch.cuda.is_available())")
colab_execute_async(session="dev", code="import time; time.sleep(30); print('done')")
colab_execution_wait(job_id="...", timeout=120)
colab_fs_write(session="dev", path="data/hello.txt", content="bonjour")
colab_shell(session="dev", command="nvidia-smi")
colab_runtime_stop(session="dev")
```

Depuis Python (mêmes primitives que les outils MCP) :

```python
from colab_mcp.manager import ColabManager

mgr = ColabManager()
print(mgr.auth.status(probe=True))
created = mgr.assign(name="dev", accelerator="T4")
print(mgr.execute_tool("dev", "1 + 1"))
print(mgr.stop("dev"))
```

## Architecture

| Fichier | Rôle |
|---|---|
| `src/colab_mcp/client.py` | Client HTTP `/tun/m/*` (assign, assignments, unassign, ccu-info) + API publique, retries et parsing. |
| `src/colab_mcp/auth.py` | Flux OAuth installed-app (loopback/remote), `TokenStore`, résolution ADC. |
| `src/colab_mcp/runtime.py` | Connexion kernel Jupyter via `jupyter-kernel-client` (WebSocket), exécution streaming, hook `colab_request` (stdin + propagation Drive), threads daemon. |
| `src/colab_mcp/contents.py` | Client Jupyter contents (ls/read/write/upload/download/delete/mkdir/move/glob). |
| `src/colab_mcp/manager.py` | Orchestration : sessions, jobs async, shell, système, pip, notebooks, Drive. |
| `src/colab_mcp/notebooks.py` | Manipulation locale `.ipynb` via `nbformat` et export vers les sorties kernel. |
| `src/colab_mcp/store.py` | Persistance JSON des sessions et settings avec filelock. |
| `src/colab_mcp/server.py` | Serveur MCP (`mcp` 2.x, `MCPServer`), 48 outils async, enveloppe d'erreurs normalisée. |

## Tests

```powershell
# Suite unitaire + intégration réelle jupyter_server (sans Colab)
.\.venv\Scripts\python.exe -m pytest -q

# Tests live contre les vrais runtimes Colab (CPU, GPU T4, TPU, MCP stdio)
$env:COLAB_MCP_LIVE = "1"
# Optionnel : allocation TPU (plus lente et soumise au quota)
$env:COLAB_MCP_LIVE_TPU = "1"
# Optionnel : montage Drive (ouvre un écran de consentement Google)
$env:COLAB_MCP_LIVE_DRIVE = "1"
.\.venv\Scripts\python.exe -m pytest tests/test_live_colab.py -q -s
```

La suite non-live couvre : client HTTP, auth (fake OAuth), store, runtime (fake kernel WS), contents, manager, notebooks, serveur MCP et une intégration réelle `jupyter_server` (5 tests : CRUD contents, cycle de vie runtime, manager full-stack, timeout).

La suite live (`tests/test_live_colab.py`) utilise le token OAuth réel et alloue de vraies VM Colab avec un état isolé (`%TEMP%\colab-mcp-live-state`, sessions `live-cpu`, `live-gpu`, `mcp-e2e`, `live-tpu`) ; chaque VM est libérée en teardown. Elle vérifie : assignation CPU/T4/TPU, exécution Python et erreurs, jobs async, shell/sysinfo/GPU, pip install, CRUD fichiers + upload/download binaire, édition et exécution de notebook, cycle de vie kernel (keepalive/info/interrupt/restart), montage Google Drive réel (propagation + `/content/drive` + listing `MyDrive`), GPU T4 (`nvidia-smi`, CUDA, matmul), TPU v5e-1 (`torch.device("tpu")`, somme et matmul sur device, sous `COLAB_MCP_LIVE_TPU=1`) et un parcours complet du serveur MCP réel via stdio (48 outils). Les volets coûteux ou intrusifs sont opt-in : `COLAB_MCP_LIVE_TPU=1` (allocation TPU) et `COLAB_MCP_LIVE_DRIVE=1` (montage Drive, qui affiche un écran de consentement Google). Un refus d'allocation (`HTTP 412/503`, quota ou capacité du compte) produit un **skip**, jamais un échec : il ne dit rien de la validité du serveur.

### Preuves de validation (17 déc. 2026, compte réel)

| Vérification | Résultat mesuré |
|---|---|
| Suite non-live | **138 passed, 12 skipped** (~105 s) |
| Suite live complète (CPU, T4, TPU, notebook, Drive, kernel, MCP stdio) | **10 passed, 2 skipped, 0 échec** (les skips sont des refus de quota GPU/TPU du compte, jamais des bugs serveur) |
| `colab_drive_mount` | `Mounted at /content/drive`, `MyDrive` lisible, reprise après approbation (`propagation.resumed=true`) |
| TPU v5e-1 | `device=tpu:0`, `sum=64.0`, `matmul=512.0` sur la VM `tpu-v5e1-…` |
| GPU T4 | `nvidia-smi` → `Tesla T4`, `torch.cuda.is_available()=True`, matmul CUDA |
| Serveur MCP réel via stdio | 48 outils listés, appel de bout en bout (assign → execute → fichiers → Drive → stop) |
| Intégration opencode | `colab_accelerators`, `colab_auth_status` (compte réel authentifié) appelés depuis l'IDE |

## Notes et limites connues

- Le cwd du kernel sur Colab est `/` (pas `/content`) ; `/content` existe néanmoins sur la VM.
- Le timeout d'exécution est un timeout d'inactivité entre messages kernel (silence), pas une durée totale.
- `colab_fs_move` est implémenté en copie + suppression (pas d'opération rename dans l'API Jupyter contents).
- Le consentement Drive navigateur est valable un temps limité (observé : OK sur une nouvelle VM ~15 min après approbation, redemandé ~40 min après). Passé ce délai, `colab_drive_mount` renvoie `auth_required` + une nouvelle URL — un clic suffit. Pendant l'attente, un heartbeat kernel empêche Colab de recycler la VM (sinon elle disparaît en ~3 min).
- Les refus d'allocation (`HTTP 412`) indiquent une limite d'usage ou une capacité insuffisante ; un `HTTP 400` signifie que l'accélérateur n'est pas accordé au compte. Dans les deux cas, libérez une session (`colab_runtime_stop`) ou changez d'accélérateur.
- Disponibilité réellement mesurée sur un compte gratuit (déc. 2026) : `CPU`, `T4` et `V5E1` allouent et fonctionnent. `L4` renvoie **HTTP 400** en `STANDARD` **et** `HIGH_RAM` → accélérateur non accordé au compte (pas un bug de mapping). `G4`, `A100`, `H100`, `V6E1` restent au catalogue backend mais ne sont pas ouverts à ce compte.
- Sur une VM `V5E1`, le TPU est réellement attaché (`TPU_ACCELERATOR_TYPE=v5e-1`, `XRT_TPU_CONFIG=localservice;0;localhost:51011`, `/dev/vfio/0`, `libtpu 0.0.50`) et s'utilise avec **`torch-tpu`**, pas `torch_xla` (absent de l'image Python 3.13) :
  ```python
  import torch
  dev = torch.device("tpu")       # -> tpu:0
  t = torch.ones((8, 8), device=dev)
  print(float(t.sum()))           # -> 64.0
  ```
  `pip install torch_xla[tpu]` **casse** ce runtime (ABI `_XLAC` / conflit `libtpu`), donc ne l'installez pas.
- `jupyter-kernel-client==0.9.0` est épinglé ; `runtime.py` force ses threads WebSocket en daemon pour qu'un processus sans `close()` ne reste jamais bloqué au shutdown.

## Licence

Apache License 2.0 — voir [LICENSE](LICENSE).

Le protocole backend (`/tun/m/assign`, propagation des credentials Drive, mode `jupyter-kernel-client`) et `src/colab_mcp/oauth_client.json` sont adaptés de [google-colab-cli](https://github.com/googlecolab/colab-cli) (Copyright 2026 Google LLC, Apache-2.0). Les fichiers concernés portent l'attribution en en-tête ; voir [NOTICE](NOTICE).

Google Colab est une marque de Google LLC. Ce projet n'est ni affilié ni approuvé par Google.