"""Five memory layouts for the same particle data, each with one kernel.

The kernel computes total kinetic energy, sum(0.5 * m * (vx^2 + vy^2 + vz^2)),
so it reads only 4 of the 10 fields stored for every particle.
"""
# PROGRAM FLOW FOR THIS FILE
#   1. Define the ten fields every particle has.
#   2. Make one block of random data.
#   3. Copy that data into each memory layout (the builders).
#   4. Compute kinetic energy from each layout (the kernels).
# This file only defines the pieces; benchmark.py calls and times them.
# 
# 'random' is used only to shuffle the linked list.
import random

# NumPy provides typed arrays stored in contiguous memory.
import numpy as np

# The order matters: column i of the raw data becomes field FIELDS[i].
FIELDS = ("x", "y", "z", "vx", "vy", "vz", "mass", "charge", "temp", "pid")


# STEP 1: the object-based building blocks.
class Particle:
    """One particle as an ordinary Python object (fields held in slots)."""
    # Slots reserve fixed attribute positions, so there is no per-object
    # dictionary. This keeps the object baseline reasonably lean.
    __slots__ = FIELDS

    def __init__(self, values):
        # Pair each field name with its value and store it on this object.
        # Each value is a separate Python float that the object points to.
        for name, value in zip(FIELDS, values):
            setattr(self, name, value)


# A node holds two references: the particle and the following node.
class Node:
    """Singly linked list node that points to a particle."""
    __slots__ = ("item", "next")

    def __init__(self, item, nxt):
        self.item = item
        self.next = nxt


# STEP 2: create the shared input data.
def make_data(n, seed=42):
    """Return an (n, 10) float64 array; every layout is built from it."""
    # A fixed seed gives the same numbers on every run, so every layout
    # (and anyone repeating the test) works on identical input.
    return np.random.default_rng(seed).random((n, len(FIELDS)))


# STEP 3: arrange the same values in different ways.
# ---------- builders ----------
def build_linked_list(data, seed=7):
    """Baseline: link the particles in shuffled order to mimic a fragmented heap."""
    # First turn every row into a Particle object.
    particles = [Particle(row) for row in data.tolist()]
    # Shuffle BEFORE linking. Following the links then jumps around memory
    # instead of visiting objects in the order they were created.
    random.Random(seed).shuffle(particles)
    # Start with an empty list.
    head = None
    # Put each particle at the front: the new node points to the old head,
    # and then becomes the head itself.
    for p in particles:
        head = Node(p, head)
    # The head is the only handle needed to reach every node.
    return head


def build_object_list(data):
    # A list stores references side by side; the objects live elsewhere.
    return [Particle(row) for row in data.tolist()]


def build_numpy_aos(data):
    """Array of structures: one contiguous buffer, 80 bytes per record."""
    # Reserve one block with room for n records of ten 8-byte floats.
    out = np.empty(len(data), dtype=[(f, "f8") for f in FIELDS])
    # Fill one field at a time. In memory the fields stay interleaved:
    # x0 y0 z0 ... pid0, x1 y1 z1 ... pid1, and so on.
    for i, name in enumerate(FIELDS):
        out[name] = data[:, i]
    return out


def build_numpy_soa(data):
    """Structure of arrays: one contiguous float64 array per field."""
    # data[:, i] is a column view that skips across rows. copy() packs it
    # into its own contiguous array: x0 x1 x2 ...
    return {name: data[:, i].copy() for i, name in enumerate(FIELDS)}


# STEP 4: the same physics, written for each layout.
# ---------- kernels ----------
def ke_linked_list(head):
    # Running sum of kinetic energy.
    total = 0.0
    node = head
    # Walk the chain until there is no next node.
    while node is not None:
        # Follow one pointer to the particle, then more to reach its floats.
        p = node.item
        total += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz)
        # Follow another pointer to move on. The next address is unknown
        # until this node has been read.
        node = node.next
    return total


def ke_object_list(particles):
    # Same sum, but the list supplies each particle directly.
    total = 0.0
    # Python still looks up each attribute and creates float objects.
    for p in particles:
        total += 0.5 * p.mass * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz)
    return total


def ke_numpy(a):
    """Works for both AoS and SoA because both are indexed by field name."""
    # Select the three velocity arrays (views, so no data is copied here).
    # For AoS each view steps 80 bytes between values; for SoA only 8.
    vx, vy, vz = a["vx"], a["vy"], a["vz"]
    # NumPy loops over the arrays in compiled code. Each arithmetic step
    # creates a temporary array before the final sum.
    return float(0.5 * np.sum(a["mass"] * (vx * vx + vy * vy + vz * vz)))


def ke_numpy_inplace(soa, scratch, tmp):
    """SoA kernel that reuses two buffers instead of allocating temporaries."""
    # scratch = vx squared (written into memory we already own).
    np.multiply(soa["vx"], soa["vx"], out=scratch)
    # tmp = vy squared, then add it to scratch.
    np.multiply(soa["vy"], soa["vy"], out=tmp)
    scratch += tmp
    # Reuse tmp for vz squared and add that too.
    np.multiply(soa["vz"], soa["vz"], out=tmp)
    scratch += tmp
    # Multiply the squared speed by mass, element by element.
    scratch *= soa["mass"]
    # Add everything up and apply the factor of one half.
    return float(0.5 * scratch.sum())
