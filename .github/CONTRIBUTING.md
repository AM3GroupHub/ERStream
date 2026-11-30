# Contributing

Open a pull request from a focused branch. Describe what changes, which models and GPUs it affects, and how you tested it. Report skipped GPU tests separately from passing tests.

- Compare changes to charges, electrostatics, derivatives, precision or generated code with the FP64 reference.
- For performance changes, report the hardware, software versions and how the timing was measured.
- Do not add credentials, local paths, model weights or restricted data. Keep existing copyright and license notices.

Use one logical change per commit, with a subject such as `fix(precision): short summary` (at most 72 characters).
