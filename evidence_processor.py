import re

from evidence_cleaner import EvidenceCleaner
from evidence_segmenter import EvidenceSegmenter


class EvidenceProcessor:

    def __init__(
        self,
        window_radius=1,
        max_overlap_words=30,
        min_segment_words=3
    ):

        if window_radius < 0:
            raise ValueError(
                "window_radius cannot be negative."
            )

        if max_overlap_words < 0:
            raise ValueError(
                "max_overlap_words cannot be negative."
            )

        self.window_radius = window_radius

        self.max_overlap_words = (
            max_overlap_words
        )

        self.cleaner = EvidenceCleaner()

        self.segmenter = EvidenceSegmenter(
            min_words=min_segment_words
        )

    @staticmethod
    def get_chunk_position(chunk_id):

        match = re.search(
            r"_p(\d+)_c(\d+)$",
            chunk_id
        )

        if match is None:
            return None

        return (
            int(match.group(1)),
            int(match.group(2))
        )

    def merge_overlapping_text(self, left, right):

        left_words = left.split()
        right_words = right.split()

        max_overlap = min(
            len(left_words),
            len(right_words),
            self.max_overlap_words
        )

        for size in range(
            max_overlap,
            0,
            -1
        ):

            if (
                left_words[-size:]
                == right_words[:size]
            ):

                return " ".join(
                    left_words
                    + right_words[size:]
                )

        return (
            left.strip()
            + " "
            + right.strip()
        ).strip()

    def create_unit(
        self,
        evidence_id,
        text,
        kind,
        chunks,
        heading=None
    ):

        return {
            "evidence_id": evidence_id,
            "text": text,
            "kind": kind,
            "heading": heading,
            "chunk_ids": [
                chunk["chunk_id"]
                for chunk in chunks
            ],
            "provenance": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "document": chunk["source"],
                    "page_number": chunk[
                        "page_number"
                    ]
                }
                for chunk in chunks
            ]
        }

    def build_chunk_units(self, chunks):

        units = []

        for chunk in chunks:

            text = self.cleaner.flatten(
                chunk["text"]
            )

            if not text:
                continue

            units.append(
                self.create_unit(
                    evidence_id=chunk["chunk_id"],
                    text=text,
                    kind="chunk",
                    chunks=[chunk]
                )
            )

        return units

    def build_segment_units(self, chunks):

        units = []

        for chunk in chunks:

            segments = self.segmenter.segment(
                chunk["text"]
            )

            for index, segment in enumerate(
                segments,
                start=1
            ):

                text = segment["text"]
                heading = segment["heading"]

                evidence_id = (
                    chunk["chunk_id"]
                    + f"_segment_{index}"
                )

                # Preserve the original segment.
                units.append(
                    self.create_unit(
                        evidence_id=evidence_id,
                        text=text,
                        kind="segment",
                        chunks=[chunk],
                        heading=heading
                    )
                )

                # Also create a contextualised
                # version when a heading exists.
                if heading:

                    contextualised = (
                        heading + "\n" + text
                    )

                    units.append(
                        self.create_unit(
                            evidence_id=(
                                evidence_id
                                + "_contextualised"
                            ),
                            text=contextualised,
                            kind="contextualised_segment",
                            chunks=[chunk],
                            heading=heading
                        )
                    )

        return units

    def build_window_units(
        self,
        selected_chunks,
        all_chunks
    ):

        units = []

        lookup = {}

        for chunk in all_chunks:

            position = self.get_chunk_position(
                chunk["chunk_id"]
            )

            if position is None:
                continue

            page, index = position

            key = (
                chunk["source"],
                page,
                index
            )

            lookup[key] = chunk

        for selected in selected_chunks:

            position = self.get_chunk_position(
                selected["chunk_id"]
            )

            if position is None:
                continue

            page, index = position

            source = selected["source"]

            neighbours = [selected]

            # Expand left, stopping at a missing
            # chunk rather than bridging a gap.
            for offset in range(
                1,
                self.window_radius + 1
            ):

                key = (
                    source,
                    page,
                    index - offset
                )

                if key not in lookup:
                    break

                neighbours.insert(
                    0,
                    lookup[key]
                )

            # Expand right using the same rule.
            for offset in range(
                1,
                self.window_radius + 1
            ):

                key = (
                    source,
                    page,
                    index + offset
                )

                if key not in lookup:
                    break

                neighbours.append(
                    lookup[key]
                )

            merged = ""

            for neighbour in neighbours:

                text = self.cleaner.flatten(
                    neighbour["text"]
                )

                if not merged:
                    merged = text
                else:
                    merged = (
                        self.merge_overlapping_text(
                            merged,
                            text
                        )
                    )

            if merged:

                units.append(
                    self.create_unit(
                        evidence_id=(
                            "window_"
                            + selected["chunk_id"]
                        ),
                        text=merged,
                        kind="window",
                        chunks=neighbours
                    )
                )

        return units

    def deduplicate(self, units):

        unique = {}

        for unit in units:

            key = self.cleaner.flatten(
                unit["text"]
            )

            if not key:
                continue

            if key not in unique:

                unique[key] = {
                    **unit,
                    "chunk_ids": list(
                        unit["chunk_ids"]
                    ),
                    "provenance": list(
                        unit["provenance"]
                    ),
                    "evidence_ids": [
                        unit["evidence_id"]
                    ],
                    "kinds": [unit["kind"]]
                }

                continue

            existing = unique[key]

            if (
                unit["evidence_id"]
                not in existing["evidence_ids"]
            ):
                existing["evidence_ids"].append(
                    unit["evidence_id"]
                )

            if unit["kind"] not in existing["kinds"]:
                existing["kinds"].append(
                    unit["kind"]
                )

            for chunk_id in unit["chunk_ids"]:

                if (
                    chunk_id
                    not in existing["chunk_ids"]
                ):
                    existing["chunk_ids"].append(
                        chunk_id
                    )

            for source in unit["provenance"]:

                if (
                    source
                    not in existing["provenance"]
                ):
                    existing["provenance"].append(
                        source
                    )

        return list(unique.values())

    def process(
        self,
        selected_chunks,
        all_chunks=None
    ):

        if not isinstance(
            selected_chunks,
            (list, tuple)
        ):
            raise TypeError(
                "selected_chunks must be a list "
                "or tuple."
            )

        if all_chunks is None:
            all_chunks = selected_chunks

        selected = [
            self.cleaner.clean_chunk(chunk)
            for chunk in selected_chunks
        ]

        selected = [
            chunk
            for chunk in selected
            if chunk["text"]
        ]

        available = [
            self.cleaner.clean_chunk(chunk)
            for chunk in all_chunks
        ]

        available = [
            chunk
            for chunk in available
            if chunk["text"]
        ]

        chunk_units = self.build_chunk_units(
            selected
        )

        segment_units = self.build_segment_units(
            selected
        )

        window_units = self.build_window_units(
            selected,
            available
        )

        combined_units = (
            chunk_units
            + segment_units
            + window_units
        )

        unique_units = self.deduplicate(
            combined_units
        )

        return {
            "chunks": chunk_units,
            "segments": segment_units,
            "windows": window_units,
            "all_units": unique_units,
            "statistics": {
                "selected_chunks": len(selected),
                "available_chunks": len(available),
                "chunk_units": len(chunk_units),
                "segment_units": len(segment_units),
                "window_units": len(window_units),
                "total_before_deduplication": len(
                    combined_units
                ),
                "total_after_deduplication": len(
                    unique_units
                ),
                "duplicates_removed": (
                    len(combined_units)
                    - len(unique_units)
                )
            }
        }