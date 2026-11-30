# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (c) 2026 Xiaoyun Yu and ERStream contributors
"""Geometric shape buckets with bounded hysteresis and a legacy capacity path."""
import math


def up(n,b):
    return -(-n//b)*b


class Buckets:
    def __init__(self, policy='legacy'):
        if policy not in ('legacy','geometric'):
            raise ValueError('invalid bucket policy')
        self.policy=policy
        self.sizes={}
        self.changes=0
        self.step_changes=0
        self.changed_tiles=set()

    def begin(self):
        self.step_changes=0
        self.changed_tiles=set()

    def size(self,key,required,quantum):
        legacy=up(required,quantum)
        old=self.sizes.get(key)
        value=legacy
        if self.policy=='geometric' and required:
            # Stay in an existing bucket until it no longer fits or exceeds
            # the 1.3x capacity guard. Shrinking therefore has hysteresis.
            alignment=quantum//8 if quantum>=128 else quantum
            cap=(int(1.3*legacy)//alignment)*alignment
            if old is not None and required<=old<=cap:
                value=old
            else:
                target=max(quantum,1.1*required)
                level=max(0,math.ceil(math.log(target/quantum)/math.log(1.1)))
                value=up(math.ceil(quantum*1.1**level),alignment)
                if value>cap:
                    value=legacy
        if old!=value and key[0] not in self.changed_tiles:
            self.changed_tiles.add(key[0])
            self.changes+=1
            self.step_changes+=1
        self.sizes[key]=value
        return value
