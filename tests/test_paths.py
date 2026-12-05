from lumilake_server import paths


def test_items_parts_strips_the_items_root() -> None:
    assert paths.items_parts(paths.ITEMS_PREFIX + "output.x.y") == ("output", "x", "y")


def test_items_parts_of_the_whole_output_is_one_segment() -> None:
    assert paths.items_parts(paths.WHOLE_OUTPUT) == ("output",)


def test_under_items_reads_the_item_list_and_its_fields() -> None:
    assert paths.under_items(paths.ITEMS)
    assert paths.under_items(paths.WHOLE_OUTPUT_PREFIX + "x")


def test_under_items_rejects_a_value_envelope_path() -> None:
    assert not paths.under_items(paths.VALUE_WHOLE_OUTPUT)


def test_whole_item_forms_are_the_three_n8n_whole_reads() -> None:
    assert paths.WHOLE_ITEM_FORMS == {paths.ITEM, paths.ITEM_JSON, paths.ITEM_OUTPUT}
