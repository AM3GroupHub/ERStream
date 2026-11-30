# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Optional aliases shared by device and ASE reporting boundaries."""

ENERGY_KEYS = ('energy_short_range', 'energy_long_range', 'atom_energy_short_range',
               'atom_energy_long_range', 'atom_energy', 'node_energy', 'node_lr_energy', 'energies')
FORCE_KEYS = ('force_short_range', 'force_long_range', 'force_charge_response', 'force_lr_total')


def validate_reporting(report_terms, report_force_terms):
    if type(report_terms) is not bool or type(report_force_terms) is not bool:
        raise ValueError('report_terms and report_force_terms must be bool')
    if report_force_terms and not report_terms:
        raise ValueError('report_force_terms requires report_terms=True')


def energy_aliases(values):
    """Native atom_energy keys match mace-er's driver; aliases match its ASE API."""
    missing = [key for key in ENERGY_KEYS[:5] if key not in values]
    if missing:
        raise ValueError('report_terms unavailable at reporting boundary: ' + ', '.join(missing))
    values.update(node_energy=values['atom_energy'], energies=values['atom_energy'],
                  node_lr_energy=values['atom_energy_long_range'])


def validate_dpa_reporting(options):
    report_terms = options.get('report_terms', False)
    report_force_terms = options.get('report_force_terms', False)
    validate_reporting(report_terms, report_force_terms)
    if report_force_terms:
        raise ValueError('DPA4C report_force_terms is unsupported: no separate SR backward at the reporting boundary')
    settings = options.get('dpa4c', {})
    if report_terms and not isinstance(settings, dict):
        raise ValueError('dpa4c options must be a mapping')
    if report_terms and settings.get('execution', 'optimized') != 'reference':
        raise ValueError('DPA4C report_terms requires reference execution: optimized boundary has no per-atom energies')
