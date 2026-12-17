# Publish this starter project to GitHub

1. On GitHub, create a new repository named `gpu-nbody-cuda` (or use the name chosen by your team).
2. Choose Public or Private according to the course requirements.
3. Create it **without** adding a README, `.gitignore`, or license because those files are already in this starter project.
4. Unzip the starter archive, open a terminal in the `gpu-nbody-cuda` folder, and run:

```bash
git init -b main
git add .
git commit -m "chore: add CUDA N-body project scaffold"
git remote add origin https://github.com/<YOUR-USERNAME>/gpu-nbody-cuda.git
git push -u origin main
```

Replace `<YOUR-USERNAME>` with the GitHub account or organization that owns the repository. Then add the other two team members as collaborators in the repository settings.

For shared work, follow the branch and pull-request workflow in `TEAM_WORKFLOW.md`.
