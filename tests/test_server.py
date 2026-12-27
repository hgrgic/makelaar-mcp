"""Tests for makelaar_mcp.server."""

import asyncio
import threading
from unittest.mock import patch

import pytest
from funda.listing import (
    Address,
    Areas,
    Listing,
    Media,
    MediaItem,
    Price,
    PriceChange,
    PriceHistory,
    PropertyDetails,
    Rooms,
    Urls,
)


@pytest.fixture(autouse=True)
def clear_listing_cache():
    from makelaar_mcp.server import _cache

    _cache.clear()


def make_listing(
    tiny_id="12345678",
    global_id=None,
    title="Teststraat 1",
    price=400_000,
    living_area=80,
    photos=(),
    url="https://www.funda.nl/detail/koop/amsterdam/huis-12345678/",
    publication_date="2024-01-15",
):
    """Helper: create a Listing with sensible defaults."""
    return Listing(
        tiny_id=tiny_id,
        global_id=global_id,
        address=Address(title=title, city="Amsterdam", postcode="1012AB"),
        price=Price(amount=price, raw={"secret": 1}),
        areas=Areas(living=living_area),
        rooms=Rooms(bedrooms=3, bathrooms_description="1 badkamer"),
        property_details=PropertyDetails(
            construction_year=2000,
            energy_label="A",
            features={"has_garden": True, "has_balcony": False},
        ),
        urls=Urls(full=url),
        media=Media(photos=tuple(photos)),
        publication_date=publication_date,
        raw={"huge": "payload"},
    )


# ---------------------------------------------------------------------------
# search_listings
# ---------------------------------------------------------------------------


def test_search_listings_returns_list():
    """search_listings returns a list of dicts with expected keys including photo_urls."""
    from makelaar_mcp.server import search_listings

    mock_listing = make_listing(
        photos=[MediaItem(id="225504764"), MediaItem(id="225504714")]
    )
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = [mock_listing]
        result = search_listings(location="amsterdam", price_max=500_000)

    assert isinstance(result, list)
    assert len(result) == 1
    row = result[0]
    for key in (
        "id",
        "title",
        "city",
        "price",
        "living_area",
        "price_per_m2",
        "bedrooms",
        "energy_label",
        "url",
        "photo_urls",
    ):
        assert key in row, f"Missing key: {key}"
    assert row["price_per_m2"] == 400_000 // 80
    assert row["photo_urls"] == [
        "https://cloud.funda.nl/valentina_media/225/504/764.jpg",
        "https://cloud.funda.nl/valentina_media/225/504/714.jpg",
    ]


def test_search_listings_reads_real_search_payload():
    """A raw funda.nl search hit survives pyfunda's parser and our trimming."""
    from funda.parsing import parse_search_results

    from makelaar_mcp.server import search_listings

    path = "/detail/koop/amsterdam/huis-teststraat-1/43362740/"
    hit = {
        "_id": "7654321",
        "_source": {
            "offering_type": ["buy"],
            "object_detail_page_relative_url": path,
            "address": {
                "street_name": "Teststraat",
                "house_number": 1,
                "city": "Amsterdam",
            },
            "price": {"selling_price": [400_000]},
            "floor_area": [80],
            "number_of_bedrooms": 3,
            "energy_label": "A",
            "thumbnail_id": [225504764],
            "publish_date": "2024-01-15T10:00:00+01:00",
        },
    }
    listings = parse_search_results({"responses": [{"hits": {"hits": [hit]}}]})
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = listings
        row = search_listings(location="amsterdam")[0]

    assert row["id"] == "43362740"
    assert row["title"] == "Teststraat 1"
    assert row["price_per_m2"] == 5_000
    assert row["url"] == "https://www.funda.nl" + path
    assert row["publication_date"] == "2024-01-15T10:00:00+01:00"
    assert row["photo_urls"] == [
        "https://cloud.funda.nl/valentina_media/225/504/764.jpg"
    ]


def test_search_listings_filters_are_accepted_by_pyfunda():
    """Our filter names match what pyfunda really accepts."""
    from funda.search import _Search

    from makelaar_mcp.server import search_listings

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = []
        search_listings(
            location="amsterdam",
            offering_type="rent",
            price_min=1,
            price_max=2,
            area_min=3,
            area_max=4,
            object_type=["house"],
            energy_label=["A"],
            radius_km=5,
            sort="price_asc",
            page=1,
        )
        call = mock_client.search.call_args
    params = _Search.from_filters(*call.args, **call.kwargs).to_params()
    assert params["offering_type"] == "rent"
    assert params["price"] == {"rent_price": {"from": 1, "to": 2}}
    assert params["floor_area"] == {"from": 3, "to": 4}
    assert params["page"] == {"from": 15}


def test_search_listings_photo_urls_empty_when_no_photos():
    """search_listings returns empty photo_urls when listing has no photos."""
    from makelaar_mcp.server import search_listings

    mock_listing = make_listing()  # no photos key
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = [mock_listing]
        result = search_listings(location="amsterdam")

    assert result[0]["photo_urls"] == []


def test_get_listing_includes_photo_urls():
    """get_listing result includes photo_urls from the full listing detail."""
    from makelaar_mcp.server import get_listing

    mock_listing = make_listing(
        photos=[
            MediaItem(url="https://cloud.funda.nl/valentina_media/225/504/764.jpg"),
            MediaItem(url="https://cloud.funda.nl/valentina_media/225/504/714.jpg"),
        ]
    )
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = mock_listing
        result = get_listing(listing_id=12345678)

    assert "photo_urls" in result
    assert result["photo_urls"][0].startswith("https://cloud.funda.nl")


def test_search_listings_lowercases_location():
    """search_listings lowercases location before passing to pyfunda."""
    from makelaar_mcp.server import search_listings

    mock_listing = make_listing()
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = [mock_listing]
        search_listings(location="Amsterdam")
        assert mock_client.search.call_args.args[0] == "amsterdam"

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.return_value = [mock_listing]
        search_listings(location=["Amsterdam", "Rotterdam"])
        assert mock_client.search.call_args.args[0] == ["amsterdam", "rotterdam"]


def test_search_listings_error_handling():
    """search_listings returns error dict when the API raises."""
    from makelaar_mcp.server import search_listings

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.search.side_effect = RuntimeError("network error")
        result = search_listings(location="amsterdam")

    assert isinstance(result, list)
    assert len(result) == 1
    assert "error" in result[0]


# ---------------------------------------------------------------------------
# get_listing
# ---------------------------------------------------------------------------


def test_get_listing_by_id():
    """get_listing returns a dict for a numeric listing ID."""
    from makelaar_mcp.server import get_listing

    mock_listing = make_listing()
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = mock_listing
        result = get_listing(listing_id=12345678)

    assert isinstance(result, dict)
    assert result["title"] == "Teststraat 1"
    mock_client.listing.assert_called_once_with(12345678)


def test_get_listing_by_url():
    """get_listing accepts a full funda.nl URL."""
    from makelaar_mcp.server import get_listing

    url = "https://www.funda.nl/detail/koop/amsterdam/huis-12345678/"
    mock_listing = make_listing()
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = mock_listing
        result = get_listing(listing_id=url)

    assert isinstance(result, dict)
    mock_client.listing.assert_called_once_with(url)


def test_get_listing_error_handling():
    """get_listing returns error dict when API raises."""
    from makelaar_mcp.server import get_listing

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.side_effect = ValueError("not found")
        result = get_listing(listing_id=99999999)

    assert "error" in result


# ---------------------------------------------------------------------------
# get_price_history
# ---------------------------------------------------------------------------


def test_get_price_history_returns_list():
    """get_price_history returns a list of price-history dicts."""
    from makelaar_mcp.server import get_price_history

    fake_history = PriceHistory(
        changes=(
            PriceChange(price=400_000, status="asking_price", raw={"x": 1}),
            PriceChange(price=380_000, status="asking_price"),
        )
    )
    mock_listing = make_listing()
    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = mock_listing
        mock_client.price_history.return_value = fake_history
        result = get_price_history(listing_id=12345678)

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["status"] == "asking_price"
    assert result[0]["_entry_count"] == 2
    assert "raw" not in result[0]


def test_get_price_history_error_handling():
    """get_price_history returns error dict when API raises."""
    from makelaar_mcp.server import get_price_history

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.side_effect = RuntimeError("timeout")
        result = get_price_history(listing_id=12345678)

    assert isinstance(result, list)
    assert "error" in result[0]


# ---------------------------------------------------------------------------
# compare_listings
# ---------------------------------------------------------------------------


def test_compare_listings_returns_comparison():
    """compare_listings fetches multiple listings and returns comparison rows."""
    from makelaar_mcp.server import compare_listings

    listing_a = make_listing(
        tiny_id="11111111", title="Aastraat 1", price=300_000, living_area=60
    )
    listing_b = make_listing(
        tiny_id="22222222", title="Bbstraat 2", price=500_000, living_area=100
    )

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.side_effect = [listing_a, listing_b]
        result = compare_listings(listing_ids=["11111111", "22222222"])

    assert isinstance(result, list)
    assert len(result) == 2
    for row in result:
        for key in (
            "tiny_id",
            "title",
            "city",
            "price",
            "living_area",
            "price_per_m2",
            "bedrooms",
            "bathrooms",
            "year_built",
            "energy_label",
            "garden",
            "url",
        ):
            assert key in row, f"Missing comparison key: {key}"


def test_compare_listings_error_handling():
    """compare_listings returns error dict when one fetch raises."""
    from makelaar_mcp.server import compare_listings

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.side_effect = RuntimeError("API down")
        result = compare_listings(listing_ids=["11111111", "22222222"])

    assert isinstance(result, list)
    assert "error" in result[0]


# ---------------------------------------------------------------------------
# calculate_dutch_mortgage
# ---------------------------------------------------------------------------


def test_dutch_mortgage_annuity_basic_keys():
    """calculate_dutch_mortgage returns all expected keys for a basic annuity mortgage."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
    )

    assert isinstance(result, dict)
    for key in (
        "property_price",
        "loan_amount",
        "mortgage_type",
        "gross_monthly_payment",
        "monthly_tax_benefit",
        "net_monthly_payment",
        "total_paid",
        "total_interest",
        "nhg_eligible",
        "transfer_tax_rate",
        "transfer_tax_amount",
        "max_mortgage",
    ):
        assert key in result, f"Missing key: {key}"


def test_dutch_mortgage_annuity_payment_math():
    """Annuity payment math is correct: P=500k, r=4.5%, n=30yr (above NHG limit)."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=500_000,
        gross_annual_income=120_000,
        annual_interest_rate_pct=4.5,
        loan_term_years=30,
    )

    assert result["loan_amount"] == 500_000
    assert result["gross_monthly_payment"] == pytest.approx(2533.43, abs=5)
    assert result["total_paid"] > result["loan_amount"]
    assert result["total_interest"] == pytest.approx(
        result["total_paid"] - result["loan_amount"], rel=1e-6
    )


def test_dutch_mortgage_zero_interest():
    """At 0% interest the monthly payment equals loan / months."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=300_000,
        gross_annual_income=80_000,
        annual_interest_rate_pct=0.0,
        loan_term_years=10,
    )

    expected = 300_000 / (10 * 12)
    assert result["gross_monthly_payment"] == pytest.approx(expected, rel=1e-6)
    assert result["total_interest"] == pytest.approx(0.0, abs=1e-6)


def test_dutch_mortgage_nhg_eligible():
    """NHG is eligible when loan ≤ €470,000 and applies premium + rate discount."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
    )

    assert result["nhg_eligible"] is True
    assert result["nhg_premium"] == round(400_000 * 0.004)
    assert result["effective_interest_rate_pct"] == pytest.approx(4.5 - 0.3, abs=0.01)


def test_dutch_mortgage_nhg_not_eligible():
    """NHG is not eligible when loan > €470,000."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=500_000,
        gross_annual_income=120_000,
    )

    assert result["nhg_eligible"] is False
    assert result["nhg_premium"] == 0
    assert result["effective_interest_rate_pct"] == pytest.approx(4.5, abs=0.01)


def test_dutch_mortgage_linear_payments():
    """Linear mortgage has decreasing payments: first > last."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=300_000,
        gross_annual_income=80_000,
        mortgage_type="linear",
        annual_interest_rate_pct=4.0,
        loan_term_years=30,
    )

    assert result["mortgage_type"] == "linear"
    n = 30 * 12
    principal_monthly = 300_000 / n
    monthly_rate = 0.037 / 12
    expected_first = principal_monthly + 300_000 * monthly_rate
    assert result["gross_monthly_payment"] == pytest.approx(expected_first, abs=1)
    assert "final_monthly_payment" in result
    assert result["final_monthly_payment"] < result["gross_monthly_payment"]
    assert result["total_interest"] > 0


def test_dutch_mortgage_tax_benefit():
    """Hypotheekrenteaftrek reduces net payment below gross."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
        annual_interest_rate_pct=4.5,
    )

    assert result["monthly_tax_benefit"] > 0
    assert result["net_monthly_payment"] < result["gross_monthly_payment"]
    annual_interest = 400_000 * 0.042
    eigenwoningforfait = 400_000 * 0.0035
    expected_benefit = (annual_interest - eigenwoningforfait) * 0.3756 / 12
    assert result["monthly_tax_benefit"] == pytest.approx(expected_benefit, abs=1)


def test_dutch_mortgage_starter_exemption():
    """First-time buyer age 18-34, price ≤ €555k: 0% transfer tax."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
        is_first_time_buyer=True,
        buyer_age=28,
    )

    assert result["transfer_tax_rate"] == 0.0
    assert result["transfer_tax_amount"] == 0


def test_dutch_mortgage_no_starter_exemption():
    """Non-first-time buyer pays 2% transfer tax."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
        is_first_time_buyer=False,
    )

    assert result["transfer_tax_rate"] == 0.02
    assert result["transfer_tax_amount"] == 8_000


def test_dutch_mortgage_max_mortgage_basic():
    """Max mortgage ≈ 4.5x combined income."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
    )

    assert result["max_mortgage"] == round(80_000 * 4.5)
    assert result["max_mortgage_details"]["combined_income"] == 80_000


def test_dutch_mortgage_max_mortgage_with_partner():
    """Partner income is added 100% to combined income."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price=600_000,
        gross_annual_income=80_000,
        partner_income=60_000,
    )

    assert result["max_mortgage_details"]["combined_income"] == 140_000
    assert result["max_mortgage"] == round(140_000 * 4.5)


def test_dutch_mortgage_student_debt_reduces_max():
    """Student debt reduces max mortgage."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result_no_debt = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
        student_debt=0,
    )
    result_with_debt = calculate_dutch_mortgage(
        tax_year=2026,
        price=400_000,
        gross_annual_income=80_000,
        student_debt=30_000,
    )

    assert result_with_debt["max_mortgage"] < result_no_debt["max_mortgage"]
    expected_reduction = 30_000 * 0.0045 * 12 * 30
    assert result_no_debt["max_mortgage"] - result_with_debt[
        "max_mortgage"
    ] == pytest.approx(expected_reduction, abs=1)


# ---------------------------------------------------------------------------
# calculate_total_cost
# ---------------------------------------------------------------------------


def test_total_cost_basic_keys():
    """calculate_total_cost returns all expected keys."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(purchase_price=400_000)

    assert isinstance(result, dict)
    for key in (
        "purchase_price",
        "costs",
        "total_additional_costs",
        "total_including_purchase",
        "cash_needed",
    ):
        assert key in result, f"Missing key: {key}"
    assert isinstance(result["costs"], list)
    assert len(result["costs"]) >= 5  # at least the mandatory costs


def test_total_cost_starter_zero_transfer_tax():
    """First-time buyer age 18-34, price ≤ €555k: 0% transfer tax."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(
        tax_year=2026,
        purchase_price=400_000,
        is_first_time_buyer=True,
        buyer_age=28,
    )

    transfer_tax = next(c for c in result["costs"] if "transfer" in c["item"].lower())
    assert transfer_tax["amount"] == 0


def test_total_cost_investor_transfer_tax():
    """Investor pays 8% (2026) transfer tax."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(
        tax_year=2026,
        purchase_price=400_000,
        is_investor=True,
    )

    transfer_tax = next(c for c in result["costs"] if "transfer" in c["item"].lower())
    assert transfer_tax["amount"] == round(400_000 * 0.08)  # €32,000


def test_total_cost_with_nhg():
    """NHG premium is included when use_nhg=True."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(
        tax_year=2026,
        purchase_price=400_000,
        use_nhg=True,
        mortgage_amount=400_000,
    )

    nhg = next(c for c in result["costs"] if "nhg" in c["item"].lower())
    assert nhg["amount"] == round(400_000 * 0.004)  # €1,600


def test_total_cost_without_nhg():
    """NHG premium is NOT included when use_nhg=False."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(purchase_price=400_000, use_nhg=False)

    nhg_items = [c for c in result["costs"] if "nhg" in c["item"].lower()]
    assert len(nhg_items) == 0


def test_total_cost_with_buyer_agent():
    """Buyer's agent cost is included when requested."""
    from makelaar_mcp.server import calculate_total_cost

    result_without = calculate_total_cost(
        tax_year=2026, purchase_price=400_000, include_buyer_agent=False
    )
    result_with = calculate_total_cost(purchase_price=400_000, include_buyer_agent=True)

    assert (
        result_with["total_additional_costs"] > result_without["total_additional_costs"]
    )
    agent = next(
        c
        for c in result_with["costs"]
        if "makelaar" in c["item"].lower() or "agent" in c["item"].lower()
    )
    assert agent["amount"] == round(400_000 * 0.015)  # 1.5%


def test_total_cost_cash_needed_equals_additional():
    """cash_needed equals total_additional_costs (bijkomende kosten from savings)."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(purchase_price=400_000)

    assert result["cash_needed"] == result["total_additional_costs"]
    assert (
        result["total_including_purchase"]
        == result["purchase_price"] + result["total_additional_costs"]
    )


def test_dutch_mortgage_error_handling():
    """calculate_dutch_mortgage returns error dict on unexpected input."""
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        tax_year=2026,
        price="not a number",  # type: ignore
        gross_annual_income=80_000,
    )
    assert "error" in result


def test_total_cost_error_handling():
    """calculate_total_cost returns error dict on unexpected input."""
    from makelaar_mcp.server import calculate_total_cost

    result = calculate_total_cost(purchase_price="not a number")  # type: ignore
    assert "error" in result


def test_rules_follow_tax_year():
    """2027 limits apply to a 2027 transfer, and unknown years are reported."""
    from makelaar_mcp.server import calculate_dutch_mortgage, calculate_total_cost

    kwargs = {
        "price": 490_000,
        "gross_annual_income": 110_000,
        "is_first_time_buyer": True,
        "buyer_age": 30,
    }
    assert calculate_dutch_mortgage(**kwargs, tax_year=2026)["nhg_eligible"] is False
    result = calculate_dutch_mortgage(**kwargs, tax_year=2027)
    assert result["nhg_eligible"] is True
    assert result["tax_deduction_rate"] == 0.3802
    assert calculate_dutch_mortgage(**kwargs, tax_year=2040)["rules_year"] == 2027

    starter = {"purchase_price": 600_000, "is_first_time_buyer": True, "buyer_age": 30}
    assert calculate_total_cost(**starter, tax_year=2026)["costs"][0]["amount"] > 0
    assert calculate_total_cost(**starter, tax_year=2027)["costs"][0]["amount"] == 0


def test_first_bracket_income_gets_lower_deduction():
    from makelaar_mcp.server import calculate_dutch_mortgage

    result = calculate_dutch_mortgage(
        price=150_000, gross_annual_income=35_000, tax_year=2026
    )
    assert result["tax_deduction_rate"] == 0.3575


def test_get_listing_drops_raw_payloads():
    from makelaar_mcp.server import get_listing

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = make_listing()
        result = get_listing(listing_id=12345678)

    assert "raw" not in str(result)
    assert "secret" not in str(result)
    assert result["features"] == ["has_garden"]
    assert result["year_built"] == 2000


def test_listing_cache_avoids_refetch_and_stays_bounded():
    from makelaar_mcp import server

    with patch("makelaar_mcp.server._client") as mock_client:
        mock_client.listing.return_value = make_listing()
        mock_client.price_history.return_value = PriceHistory()
        server.get_listing(listing_id=12345678)
        server.get_price_history(listing_id="12345678")
        assert mock_client.listing.call_count == 1
        for i in range(40):
            server.get_listing(listing_id=20_000_000 + i)
    assert len(server._cache) == server._CACHE_SIZE


def test_slow_tool_does_not_block_event_loop():
    """The loop keeps running (health checks) while funda.nl is slow."""
    from makelaar_mcp import server

    release = threading.Event()

    async def scenario():
        with patch("makelaar_mcp.server._client") as mock_client:
            mock_client.listing.side_effect = lambda _: (
                release.wait(5) and make_listing()
            )
            call = asyncio.create_task(
                server.mcp.call_tool("get_listing", {"listing_id": 12345678})
            )
            await asyncio.sleep(0.2)
            assert not call.done()
            release.set()
            await call

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_tool_schemas_survive_thread_wrapper():
    from makelaar_mcp import server

    tools = {t.name: t for t in asyncio.run(server.mcp.list_tools())}
    assert len(tools) == 6
    assert "price_max" in tools["search_listings"].inputSchema["properties"]
    assert "ALWAYS call this tool" in tools["get_listing"].description
