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


def test_declared_paths_keep_their_wire_spelling() -> None:
    """The declared paths reach a workflow's stored reads, so their spellings are
    the wire format a producer and a consumer agree on."""
    assert paths.ITEMS == "items"
    assert paths.WHOLE_OUTPUT == "items.output"
    assert paths.TABLE_PATH == "items.table"
    assert paths.CONTENT_PATH == "items.content"
    assert paths.JSON_RESULT == "items.json"
    assert paths.VALUE_WHOLE_OUTPUT == "value.items.output"
    assert paths.API_ROWS_CHOICE == "items.rows.json.choices[0].message.content"
    assert paths.API_ITEM_CHOICE == "items.json.choices[0].message.content"


def test_n8n_whole_item_forms_keep_their_wire_spelling() -> None:
    assert paths.ITEM == "item"
    assert paths.ITEM_JSON == "item.json"
    assert paths.ITEM_OUTPUT == "item.output"


def test_envelope_fields_keep_their_wire_spelling() -> None:
    assert paths.ITEMS_FIELD == "items"
    assert paths.OUTPUT_FIELD == "output"
    assert paths.VALUE_FIELD == "value"
