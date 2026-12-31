# Reporting bugs and feature requests

The issue tracking system is available on GitHub in the [pyHi-M/pyHiM repository](https://github.com/pyHi-M/pyHiM/issues).

## For documentation reviewer

### 1. Clone *pyHiM* repository

Create a folder where you want to install *pyHiM* and go inside to clone the repository. Standard location to do it is: ```$HOME/Repositories/pyHiM```

```bash
mkdir $HOME/Repositories
cd $HOME/Repositories
```

Choose your clone method between HTTPS or SSH key:
- HTTPS
    ```bash
    git clone https://github.com/pyHi-M/pyHiM.git
    ```
- SSH
    ```bash
    git clone git@github.com:pyHi-M/pyHiM.git
    ```

### 2. Switch on the documentation branch

Use the branch matching the documentation you are editing. Stable documentation follows the released version tag. For upcoming changes, start from `development`:

```shell
git checkout development
```

Don't forget to update your local `development` branch with remote `development`:

```shell
git pull
```

### 3. Create a new branch for your modification

Create and switch on this new branch:
```shell
git checkout -b doc/name_of_my_branch
```

### 4. Fix what you want

You're reading the [online documentation](https://pyhim.readthedocs.io/en/stable/index.html) and you find something to fix:

- Check your web link like https://pyhim.readthedocs.io/en/stable/**user_guide/pyhim_presentation**.html
- With your file editor, go to `pyHiM` > `docs` > `source` > **user_guide > pyhim_presentation**.md
- Fix what you want

### 5. Share your modifications

- `git add -A`
- `git commit -m "write your message here"`
- `git push`
- Create a pull request [on github](https://github.com/pyHi-M/pyHiM/pulls)
- wait for a developer to validate the PR

### THANKS!
