"""
tanvi.tasks — Goal-driven task engine.

One spoken assignment ("find all my resumes and put them in a folder") becomes a task that
TANVI plans and carries out step by step in the background, with:

- scope.py / extract.py / doc_index.py / scanner.py: read every eligible document, account for each one
- classifier.py: decide by content whether a document belongs to any category the user names
- fileops.py: native create/move/copy/rename with identity checks, verification, journal and undo
- state.py / tools.py / engine.py / manager.py: task state, tools, the plan-act-verify loop,
  task-scoped approvals, and routing of the user's speech while a task runs
"""
