# Top of The Hops — chart backlog

Which developer tools are gaining ground, and how is the way we build and check software changing?

Start with code verification. Keep collecting the full snapshots so a Workbench experiment can become a public chart with its history intact. Previously retired topics are out of scope.

## 1. Split Programming error checkers

- [ ] Replace the current chart with the three charts below. Preview all three against historical snapshots before publishing. Keep the old section link working.
- [ ] Use explicit package lists for the published comparisons. Use description searches in Workbench to find candidates and flag new entrants. Verify package names, taps and historical coverage before adding them. Examples below include tools that may be distributed outside Homebrew.

### Linters and static analysers

Which tools catch likely bugs in source code without running it?

- [ ] Start with ShellCheck, Ruff, golangci-lint, Biome, Cppcheck and Pylint. Check coverage for ESLint, oxlint, Flake8 and Clippy.
- [ ] Label the target language. Compare alternatives within a language where possible, such as Ruff and Pylint. Exclude formatters that only change presentation.
- [ ] Review ast-grep for overlap with code search. Include it here only if the chart explicitly covers structural analysis.

### Python type checkers

Which Python type checkers are gaining ground relative to one another?

- [ ] Start with ty, Pyrefly and Pyright. Check mypy, basedpyright and Pyre against the raw snapshots.
- [ ] Plot all qualifying candidates together, including smaller tools that fell outside the old top ten. Distinguish missing observations from zero installs.

### Security and dependency scanners

What are developers installing to check code, dependencies and configuration?

- [ ] Move cargo-deny here. Group candidates by the problem they detect. Split into smaller charts if several groups have enough history for meaningful comparisons.

| Check | Examples to investigate |
| --- | --- |
| Source code vulnerabilities | Semgrep, Bandit, gosec |
| Vulnerable dependencies and images | OSV-Scanner, Grype, Trivy, cargo-audit |
| Secrets in code and history | Gitleaks, TruffleHog |
| Dependency and licence policies | cargo-deny, licensecheck |
| Infrastructure configuration | Checkov, KICS |

## 2. Compare terminal and desktop packages

- [ ] Add a paired view showing weekly rolling 30-day install counts for both packages. Keep the dates and scale identical within each pair.
- [ ] Show the desktop package's share of combined installs alongside absolute counts. Leave gaps when either count is missing or the denominator is zero.
- [ ] Flag bundled CLIs and companion apps. A person can install both packages. The ratio measures package distribution, not interface preference or switching.

| Product | Terminal package | Desktop package |
| --- | --- | --- |
| OpenCode | `opencode` | `opencode-desktop` |
| Ollama | `ollama` | `ollama-app` |
| OpenClaw | `openclaw-cli` | `openclaw` |
| Antigravity | `antigravity-cli` | `antigravity` |
| Podman | `podman` | `podman-desktop` |
| Docker | `docker` | `docker-desktop` |

## 3. Explore new categories in Workbench

- [ ] **Session management and multiplexing.** Track tmux, Zellij, Rex (`rex-app`), cmux and WezTerm. Distinguish standalone multiplexers from terminals with built-in session management. Can users resume work on another device?
- [ ] **Git worktrees and parallel development.** Check Worktrunk, git-wt and git-worktree-switcher. Evaluate Git Town separately as a broader workflow tool. Document that built-in `git worktree` usage is invisible here.
- [ ] **Code search and navigation.** Compare text search (ripgrep, ugrep), structural search (ast-grep, Comby) and symbol navigation (Universal Ctags). Assess tree-sitter and fd as supporting tools. Avoid ranking parsers and file finders as substitutes for text search.
- [ ] **Runtime and version managers.** Check mise, asdf, nvm, fnm, pyenv, uv and rustup. Group by ecosystem and flag multi-language tools. Compare with direct runtime installs to investigate changes in installation channels.
- [ ] **Automated testing.** Check coverage separately for browser automation (Playwright, Selenium), API testing (Hurl, Newman), load testing (k6, Vegeta), property-based testing (Hypothesis, fast-check) and mutation testing (mutmut, Stryker). Keep groups in Workbench if most installs happen through project dependencies.
- [ ] **Emerging challengers.** Backtest Antigravity CLI against OpenCode, Rex against other terminals, and ty against Pyright. Show starting volume, absolute growth and sustained rank changes. Distinguish a newcomer passing a growing incumbent from one passing a declining incumbent.

## 4. Test whether verification tools are growing alongside coding agents

- [ ] Build a Workbench chart with fixed groups for coding agents (Codex, Claude Code, OpenCode), linters (ShellCheck, Ruff, golangci-lint), type checkers (ty, Pyrefly, Pyright) and scanners (Gitleaks, Trivy, Semgrep). Confirm a common period with adequate coverage first.
- [ ] Sum the same packages at each snapshot. Index each group to 100 at the first complete, non-zero baseline. Show the raw counts and dates. Do not reconstruct history from a changing top ten.
- [ ] Compare with overall Homebrew activity using the full dumps. Normalise formula installs on request and cask installs separately. Check whether the result survives removing each group's largest package.
- [ ] Inspect package renames, release spikes and missing weeks. Adjacent 30-day windows overlap. Compare more widely spaced snapshots before describing a sustained change.
- [ ] Report whether the trends move together. These aggregates cannot identify shared users, checks run by agents or a causal effect of code generation.

## 5. Revisit languages and organise the report

- [ ] Keep Languages and runtimes, JavaScript runtimes and Python package managers. Label the measures as Homebrew installs. Compare Node, Bun and Deno alongside runtime managers, and Python alongside uv and pyenv.
- [ ] Explore language choice separately using the primary language of newly created public GitHub repositories. Define how to handle forks, templates and repositories without a detected language. This cannot identify AI-generated code.
- [x] Group existing charts into sections and add a section index. Use Verifying code until the section also covers code search and navigation.

| Section | Current and planned charts |
| --- | --- |
| What’s changing | Top gainers, new entries, emerging challengers |
| AI and development environments | Coding and general-purpose agents, LLM runners, editors, terminals, session management, worktrees, terminal vs. desktop |
| Building and running software | Languages, runtimes, package and version managers, local containers, cloud CLIs |
| Verifying code | Programming error checkers, then linters, Python type checkers, security and dependency scanners. Add code search when expanding the section. |

## 6. Check before publishing

- [ ] Preview each candidate against historical data, including observations below the database import threshold. Keep sparse or misleading comparisons in Workbench.
- [ ] Verify aliases and package identities before stitching histories together. Review the transition from `cursor` to `grok-build-app` as a test case. Avoid double-counting overlapping names or tools that appear in multiple charts.
- [ ] Update `charts.py`, chart descriptions, navigation, README and tests. Cover package membership, missing values, alias handling and paired-share calculations.
- [ ] Run `python -m unittest discover`, regenerate `docs/charts.json` with `python charts.py > docs/charts.json`, and check chart labels, links and legends on desktop and mobile.
