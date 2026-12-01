#!/usr/bin/env python3
"""Plan a candidate shelf-aisle route from a saved geometry inventory; no Isaac imports."""

import argparse
import heapq
import json
import math
from pathlib import Path


def plan(inventory, spacing=0.75, height=1.7, clearance=0.35):
    geometry = inventory["geometry"]
    shelves = [item for item in geometry if "sm_rackshelf" in item["path"].lower()]
    if not shelves:
        raise ValueError("No RackShelf geometry found; cannot infer aisle layout.")
    # Merge shelf bands, then use the gaps as aisle centers.
    bands = []
    for shelf in sorted(shelves, key=lambda item: item["min"][0]):
        left, right = shelf["min"][0], shelf["max"][0]
        if bands and left <= bands[-1][1] + 0.3:
            bands[-1][1] = max(bands[-1][1], right)
        else:
            bands.append([left, right])
    aisles = [
        (left_band[1] + right_band[0]) / 2
        for left_band, right_band in zip(bands, bands[1:])
        if right_band[0] - left_band[1] > 2 * clearance + 0.5
    ]
    if not aisles:
        raise ValueError("No sufficiently wide gaps between shelf bands.")
    walls = [item for item in geometry if "sm_walla_" in item["path"].lower()]
    if not walls:
        raise ValueError("No warehouse walls found; refusing to use exterior floor tiles as free space.")
    xmin = min(wall["min"][0] for wall in walls) + clearance
    xmax = max(wall["max"][0] for wall in walls) - clearance
    ymin = min(wall["min"][1] for wall in walls) + clearance
    ymax = max(wall["max"][1] for wall in walls) - clearance

    # Project floor-to-camera obstacles conservatively onto the grid.
    obstacles = [
        item for item in geometry
        if item["max"][2] >= 0.2
        and item["min"][2] <= height + 0.25
        and not item.get("roof_name_match")
        and "floor" not in item["path"].lower()
    ]
    floors = [
        item for item in geometry
        if "sm_floor" in item["path"].lower() and abs(item["max"][2]) < 0.1
    ]
    if not floors:
        raise ValueError("No floor tiles found for support checks.")
    resolution = 0.25
    nx = math.floor((xmax - xmin) / resolution) + 1
    ny = math.floor((ymax - ymin) / resolution) + 1
    if nx * ny > 500000:
        raise ValueError("Unexpected inventory scale: navigation grid too large.")

    def cell_to_world(cell):
        return xmin + cell[0] * resolution, ymin + cell[1] * resolution

    def cells_for(box, margin):
        lower, upper = box["min"], box["max"]
        first_x = max(0, math.ceil((lower[0] - margin - xmin) / resolution))
        last_x = min(nx - 1, math.floor((upper[0] + margin - xmin) / resolution))
        first_y = max(0, math.ceil((lower[1] - margin - ymin) / resolution))
        last_y = min(ny - 1, math.floor((upper[1] + margin - ymin) / resolution))
        for ix in range(first_x, last_x + 1):
            for iy in range(first_y, last_y + 1):
                yield ix, iy

    supported = set()
    for floor in floors:
        supported.update(cells_for(floor, 0))
    blocked = set()
    for obstacle in obstacles:
        blocked.update(cells_for(obstacle, clearance + resolution / 2))
    free = supported - blocked

    def snap_to_free_cell(x, y):
        candidates = []
        for cell in free:
            cell_x, cell_y = cell_to_world(cell)
            if abs(cell_x - x) <= 2 and abs(cell_y - y) <= 2:
                candidates.append((math.hypot(cell_x - x, cell_y - y), cell))
        if not candidates:
            raise ValueError(f"No free candidate cell near aisle endpoint {(x, y)}.")
        return min(candidates)[1]

    def find_grid_path(start, goal):
        queue = [(0, start)]
        previous = {start: None}
        cost = {start: 0}
        while queue:
            _, current = heapq.heappop(queue)
            if current == goal:
                result = []
                while current is not None:
                    result.append(current)
                    current = previous[current]
                return result[::-1]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = current[0] + dx, current[1] + dy
                next_cost = cost[current] + 1
                if neighbor in free and next_cost < cost.get(neighbor, math.inf):
                    cost[neighbor] = next_cost
                    previous[neighbor] = current
                    heuristic = abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                    heapq.heappush(queue, (next_cost + heuristic, neighbor))
        raise ValueError(
            f"No connected route between {cell_to_world(start)} and {cell_to_world(goal)}; "
            "inspect the inventory/clearance."
        )

    shelf_low = min(shelf["min"][1] for shelf in shelves)
    shelf_high = max(shelf["max"][1] for shelf in shelves)
    endpoints = []
    for index, x in enumerate(aisles):
        ends = [shelf_low - 2, shelf_high + 2]
        if index % 2:
            ends.reverse()
        endpoints.extend(snap_to_free_cell(x, y) for y in ends)
    path = [endpoints[0]]
    for goal in endpoints[1:]:
        path.extend(find_grid_path(path[-1], goal)[1:])

    # Sample checked cells without shortcutting turns.
    stride = max(1, math.floor(spacing / resolution))
    indices = list(range(0, len(path), stride))
    if indices[-1] != len(path) - 1:
        indices.append(len(path) - 1)
    poses = []
    for station, index in enumerate(indices):
        x, y = cell_to_world(path[index])
        lookahead_index = min(index + 4, len(path) - 1)
        ahead_x, ahead_y = cell_to_world(path[lookahead_index])
        if lookahead_index == index:
            behind_x, behind_y = cell_to_world(path[max(0, index - 4)])
            ahead_x, ahead_y = x + x - behind_x, y + y - behind_y
        heading = math.atan2(ahead_y - y, ahead_x - x)
        for label, degrees in (("forward", 0), ("left", 40), ("right", -40)):
            angle = heading + math.radians(degrees)
            poses.append({
                "label": f"station_{station:04d}_{label}",
                "eye": [x, y, height],
                "target": [x + 5 * math.cos(angle), y + 5 * math.sin(angle), height],
            })
    route = {
        "description": "Candidate serpentine aisle route; requires pilot visual review, not collision certification.",
        "meters_per_unit_reported": inventory["meters_per_unit"],
        "coordinate_units": "scene units; physical scale unverified",
        "grid_resolution": resolution,
        "clearance": clearance,
        "requested_station_spacing": spacing,
        "aisle_centers_x": aisles,
        "bounds_xy": [xmin, ymin, xmax, ymax],
        "path": [[*cell_to_world(cell), height] for cell in path],
        "poses": poses,
        "obstacle_count": len(obstacles),
    }
    return route, obstacles


def render_route_svg(route, obstacles):
    xmin, ymin, xmax, ymax = route["bounds_xy"]

    def world_to_svg(x, y):
        return 40 + (x - xmin) * 15, 40 + (ymax - y) * 15

    width, height = (xmax - xmin) * 15 + 80, (ymax - ymin) * 15 + 80
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for obstacle in obstacles:
        lower, upper = obstacle["min"], obstacle["max"]
        x, y = world_to_svg(lower[0], upper[1])
        color = "#b88d56" if "rack" in obstacle["path"].lower() else "#999999"
        obstacle_width = max(1, (upper[0] - lower[0]) * 15)
        obstacle_height = max(1, (upper[1] - lower[1]) * 15)
        svg.append(
            f'<rect x="{x}" y="{y}" width="{obstacle_width}" '
            f'height="{obstacle_height}" fill="{color}"/>'
        )
    points = ' '.join(
        f'{x},{y}' for x, y in (world_to_svg(p[0], p[1]) for p in route["path"])
    )
    svg.append(f'<polyline points="{points}" fill="none" stroke="#1768d1" stroke-width="3"/>')
    x, y = world_to_svg(*route["path"][0][:2])
    svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="green"/>')
    svg.append(
        '<text x="5" y="18" font-size="12">Candidate route: blue; start: green; '
        'shelves: brown; other obstacles: gray; +Y up, +X right</text></svg>'
    )
    return '\n'.join(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New external planning directory")
    parser.add_argument("--spacing", type=float, default=0.75)
    parser.add_argument("--height", type=float, default=1.7)
    parser.add_argument("--clearance", type=float, default=0.35)
    args = parser.parse_args()
    if min(args.spacing, args.height, args.clearance) <= 0:
        parser.error("Spacing, height, and clearance must be positive scene-unit values.")

    inventory = json.loads(args.inventory.read_text())
    route, obstacles = plan(inventory, args.spacing, args.height, args.clearance)
    route["inventory_source"] = str(args.inventory.resolve())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "route.json").write_text(json.dumps(route, indent=2) + "\n")
    (args.output / "route.svg").write_text(render_route_svg(route, obstacles))
    print(
        f"Saved {args.output}/route.json and route.svg; "
        f"{len(route['poses'])} candidate images. Review before capture."
    )


if __name__ == "__main__":
    main()
