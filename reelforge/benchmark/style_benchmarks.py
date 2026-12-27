"""Same-track x multi-style publicly verifiable viral benchmark registry.

Defines 7 mainstream visual tracks with 30 publicly documented reference profiles
and quantifiable craft thresholds to prevent flat, repetitive, toy-quality output.
All reach/conversion projections remain UNVERIFIED; these metrics enforce structural
and photographic craft parity with top-performing references in each visual track.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ViralReference:
    """One publicly verifiable viral reference anchored to a visual track."""

    ref_id: str
    title: str
    creator_or_brand: str
    style_id: str
    source_url: str
    public_scale_note: str
    hook_0_2s: str
    pacing_transitions: str
    minimal_copy_craft: str
    trust_anti_toy_signal: str
    ending_loop_mechanism: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StyleThresholds:
    """Quantifiable hard thresholds for one visual track."""

    first_motion_s: float
    asl_range_s: tuple[float, float]
    min_distinct_transitions: int
    max_repeat_shot_ratio: float
    min_dynamic_range_luma: float
    min_micro_contrast: float
    min_text_free_ratio: float
    min_wcag_contrast: float
    min_excellence_score: float = 85.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["asl_range_s"] = list(self.asl_range_s)
        return d


@dataclass(frozen=True)
class StyleBenchmark:
    """Complete same-track benchmark specification for a visual style."""

    style_id: str
    name: str
    track_summary: str
    thresholds: StyleThresholds
    camera_profile: dict[str, Any]
    lighting_profile: dict[str, Any]
    color_profile: dict[str, Any]
    audio_profile: dict[str, Any]
    cloud_tier_priority: tuple[str, ...]
    references: tuple[ViralReference, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "style_id": self.style_id,
            "name": self.name,
            "track_summary": self.track_summary,
            "thresholds": self.thresholds.to_dict(),
            "camera_profile": dict(self.camera_profile),
            "lighting_profile": dict(self.lighting_profile),
            "color_profile": dict(self.color_profile),
            "audio_profile": dict(self.audio_profile),
            "cloud_tier_priority": list(self.cloud_tier_priority),
            "reference_count": len(self.references),
            "references": [r.to_dict() for r in self.references],
        }


STYLE_BENCHMARKS: dict[str, StyleBenchmark] = {
    "luxury_editorial": StyleBenchmark(
        style_id="luxury_editorial",
        name="Luxury Editorial Cinema",
        track_summary=(
            "Silent or whisper-paced quiet-luxury campaigns built on generous negative space, "
            "tactile macro surfaces, golden-hour falloff, and editorial serif restraint."
        ),
        thresholds=StyleThresholds(
            first_motion_s=0.25,
            asl_range_s=(1.8, 3.6),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=135.0,
            min_micro_contrast=15.0,
            min_text_free_ratio=0.55,
            min_wcag_contrast=7.0,
        ),
        camera_profile={
            "lens_mm": "50-85mm prime / 100mm macro",
            "movement": "slow orbital dolly, deliberate push-in, calm handheld breathing",
            "depth_of_field": "shallow f/1.8-f/2.8 natural optical falloff",
            "framing": "clean headroom, generous negative space, zero crowded HUD corners",
        },
        lighting_profile={
            "key_to_fill_ratio": "4:1 to 6:1 sculpted contrast",
            "color_temp_k": "3800K-5200K warm directional daylight or dark-studio key",
            "volumetric_haze": "subtle directional sunbeam or studio rim bloom",
            "rim_light": "crisp specular rim separating silhouette from dark ground",
            "rolloff": "filmic AgX highlight rolloff with rich unclipped blacks",
        },
        color_profile={
            "palette_strategy": "muted neutral ground with one disciplined brand accent",
            "contrast_curve": "filmic S-curve, deep charcoal shadow floor",
            "saturation_band": "controlled mid-low editorial saturation (zero neon clipping)",
            "lut_hint": "commercial_clean / warm_editorial",
        },
        audio_profile={
            "lufs_target": -14.4,
            "true_peak_max_dbtp": -2.0,
            "sub_bass_hook_s": 0.05,
            "foley_focus": "restrained real-material micro-foley (-24 to -20 dBFS)",
            "voiceover_policy": "silent editorial preferred (zero synthetic TTS)",
        },
        cloud_tier_priority=("flow_2k_veo", "colab_blender_cycles_gpu", "comfy_flux_wan"),
        references=(
            ViralReference(
                ref_id="lux_apple_shot_on_iphone",
                title="Shot on iPhone Macro & Cinema Films",
                creator_or_brand="Apple",
                style_id="luxury_editorial",
                source_url="https://www.apple.com",
                public_scale_note="Flagship YouTube channel (>160M subscribers) with multi-million-view macro films.",
                hook_0_2s="Optical water/light macro paired with deep sub-bass pulse on frame 1.",
                pacing_transitions="Beat-locked alternation between slow-motion macro and wide architectural motion.",
                minimal_copy_craft="Near-zero mid-film copy; single restrained wordmark on clean breathing plate.",
                trust_anti_toy_signal="Real optical refraction, authentic lens flare, disciplined dynamic range.",
                ending_loop_mechanism="Crisp brand title resolve with lingering acoustic tail and zero hard sell.",
            ),
            ViralReference(
                ref_id="lux_rhode_quiet_luxury",
                title="Rhode Lip Case & Quiet-Luxury Mirror Campaigns",
                creator_or_brand="Rhode",
                style_id="luxury_editorial",
                source_url="https://www.rhodeskin.com",
                public_scale_note="Hundreds of millions of cross-platform organic views on Lip Case launch cycle.",
                hook_0_2s="Muted stone/cream palette with natural unhurried hand gesture in frame 1.",
                pacing_transitions="2.0-3.2s unhurried editorial cuts letting viewers inspect texture and posture.",
                minimal_copy_craft="Readable in under 1 second muted; minimal fine typography with wide negative space.",
                trust_anti_toy_signal="Natural daylight shadows, cohesive neutral palette, zero discount badges.",
                ending_loop_mechanism="Aspirational walk-off or mirror glance leaving lifestyle desire without CTA clutter.",
            ),
            ViralReference(
                ref_id="lux_jacquemus_editorial",
                title="Jacquemus Minimalist Fashion Vignettes",
                creator_or_brand="Jacquemus",
                style_id="luxury_editorial",
                source_url="https://www.jacquemus.com",
                public_scale_note="Multi-million-view organic Reels and TikTok fashion films.",
                hook_0_2s="Architectural silhouette contrast against crisp natural sun and shadow geometry.",
                pacing_transitions="Clean hard cuts and spatial scale jumps instead of gimmicky effects.",
                minimal_copy_craft="Zero voiceover; iconic sculptural silhouette carries brand memory alone.",
                trust_anti_toy_signal="Real textile grain, calibrated outdoor sunlight, art-gallery composition.",
                ending_loop_mechanism="Abrupt confident resolve at peak visual intrigue encouraging immediate rewatch.",
            ),
            ViralReference(
                ref_id="lux_fenty_texture_swatch",
                title="Fenty Beauty Macro Texture & Swatch Films",
                creator_or_brand="Fenty Beauty",
                style_id="luxury_editorial",
                source_url="https://fentybeauty.com",
                public_scale_note="Major launch cycles exceeding 260M global short-form views with verified retail halo lift.",
                hook_0_2s="High-definition fluid drip and glossy pigment spread filling frame within 0.5s.",
                pacing_transitions="1.4-2.4s cuts alternating macro formula flow with genuine reaction close-ups.",
                minimal_copy_craft="Texture-first proof communicates quality without technical wall-of-text.",
                trust_anti_toy_signal="Raw realistic specular gloss and authentic skin/surface micro-detail.",
                ending_loop_mechanism="Confident close-up smile resolving cleanly to high-contrast pack hero.",
            ),
        ),
    ),
    "hyper_asmr_bev_food": StyleBenchmark(
        style_id="hyper_asmr_bev_food",
        name="Hyper-Sensory Beverage & Food ASMR",
        track_summary="Zero-language-barrier tactile food and beverage shorts driven by macro liquid physics, ice clink acoustics, speed-ramped pours, and seamless loops.",
        thresholds=StyleThresholds(
            first_motion_s=0.20,
            asl_range_s=(1.1, 2.6),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=140.0,
            min_micro_contrast=18.0,
            min_text_free_ratio=0.55,
            min_wcag_contrast=6.0,
        ),
        camera_profile={
            "lens_mm": "85-100mm macro + 35mm POV tabletop",
            "movement": "speed-ramped impact push, crisp locked POV ice drop, match-cut whip",
            "depth_of_field": "razor macro focus plane isolating droplets and crystal ice edges",
            "framing": "hero glass centered in upper-mid safe zone with sunlit tabletop depth",
        },
        lighting_profile={
            "key_to_fill_ratio": "5:1 strong backlight/sidelight through translucent liquid",
            "color_temp_k": "4500K-5600K crisp afternoon sunlight or studio specular",
            "volumetric_haze": "light caustic scatter through ice and glass walls",
            "rim_light": "bright specular liquid edge and condensation bead glint",
            "rolloff": "punchy highlights without blowing out glass speculars",
        },
        color_profile={
            "palette_strategy": "deep rich liquid contrast against bright ice highlights and warm wood",
            "contrast_curve": "crisp high micro-contrast curve for liquid clarity",
            "saturation_band": "vibrant appetizing natural tones (never muddy grey)",
            "lut_hint": "warm_film / commercial_clean",
        },
        audio_profile={
            "lufs_target": -14.0,
            "true_peak_max_dbtp": -1.5,
            "sub_bass_hook_s": 0.05,
            "foley_focus": "authentic crisp ice/liquid transients (-22 to -18 dBFS, zero plastic proxies)",
            "voiceover_policy": "zero narration; real physical foley + rhythmic bed",
        },
        cloud_tier_priority=("flow_2k_veo", "colab_blender_cycles_gpu", "comfy_wan_v2a"),
        references=(
            ViralReference(
                ref_id="asmr_bayashi_tv",
                title="Bayashi TV High-Velocity Culinary Shorts",
                creator_or_brand="Bayashi TV",
                style_id="hyper_asmr_bev_food",
                source_url="https://www.youtube.com/@BayashiTV_",
                public_scale_note="Individual YouTube Shorts surpassing 1B views; dozens over 100M-200M views.",
                hook_0_2s="Frame-1 macro crunch or fluid impact with crisp real audio and zero preamble.",
                pacing_transitions="0.8-1.8s fast action cuts interleaved with dramatic slow-motion speed ramps.",
                minimal_copy_craft="Zero narration and near-zero text; physical cause-and-effect speaks globally.",
                trust_anti_toy_signal="Real culinary texture micro-detail and authentic acoustic transients.",
                ending_loop_mechanism="Instant first-bite reaction looping seamlessly back to opening motion.",
            ),
            ViralReference(
                ref_id="asmr_zach_choi",
                title="Zach Choi Studio-Dark Food ASMR",
                creator_or_brand="Zach Choi",
                style_id="hyper_asmr_bev_food",
                source_url="https://www.youtube.com/@ZachChoi",
                public_scale_note="Over 15B cumulative YouTube views built on dialogue-free ASMR cinematography.",
                hook_0_2s="Ultra-close glossy macro shot against dark studio backdrop with crystal-clear foley.",
                pacing_transitions="Silence-to-transient acoustic alternation rather than flashy transitions.",
                minimal_copy_craft="100% silent narration; high-craft audio carries immersion.",
                trust_anti_toy_signal="Clean dark-field lighting highlighting authentic specular moisture and crispness.",
                ending_loop_mechanism="Clean final bite cut with zero rambling outro.",
            ),
            ViralReference(
                ref_id="asmr_korean_home_cafe",
                title="Korean Home Cafe Sunlit Pour Ecosystem",
                creator_or_brand="Korean Home Cafe Creators",
                style_id="hyper_asmr_bev_food",
                source_url="https://www.youtube.com/results?search_query=%ED%99%88%EC%B9%B4%ED%8E%98+ASMR",
                public_scale_note="Evergreen multi-million-view Shorts/YouTube genre (2M-8M+ per viral pour).",
                hook_0_2s="Crystal ice cubes dropping into sunlit empty glass with sharp clink on beat 1.",
                pacing_transitions="Ordered tactile sequence: glass -> ice -> pour cloud swirl -> lift.",
                minimal_copy_craft="Zero voiceover; clean wooden desk and sunlit shadow geometry sell calm.",
                trust_anti_toy_signal="Natural angled window light and true translucent refractive glass.",
                ending_loop_mechanism="Cup lift into sunlight loops smoothly back to empty glass drop.",
            ),
            ViralReference(
                ref_id="asmr_poppi_soda",
                title="Poppi Color-Pop Prebiotic Soda Stories",
                creator_or_brand="Poppi",
                style_id="hyper_asmr_bev_food",
                source_url="https://drinkpoppi.com",
                public_scale_note="Founder origin clip >26M views; official TikTok >183M cumulative views.",
                hook_0_2s="High-contrast can pop and fizz sound stopping thumbs in under 0.3s.",
                pacing_transitions="1.5-2.2s match cuts contrasting bland routine against vibrant pour ritual.",
                minimal_copy_craft="Bold 5-8 word lifestyle punchlines without ingredient walls.",
                trust_anti_toy_signal="Organic natural light and genuine creator enjoyment before paid scaling.",
                ending_loop_mechanism="Delighted first-sip expression cleanly framing iconic can silhouette.",
            ),
            ViralReference(
                ref_id="asmr_olipop_creators",
                title="OLIPOP Visual-Hammer Creator Flywheel",
                creator_or_brand="OLIPOP",
                style_id="hyper_asmr_bev_food",
                source_url="https://drinkolipop.com",
                public_scale_note="Over 1.6B hashtag views and 1.3B+ creator views with low-CPM organic lift.",
                hook_0_2s="Fridge grab and frosty pour into ice within first second.",
                pacing_transitions="1.5-2.5s ritual beats rotating angle and framing on every cut.",
                minimal_copy_craft="Repeatable packaging visual hammer replaces repetitive spoken slogans.",
                trust_anti_toy_signal="Authentic kitchen/desk daylight and unscripted peer reactions.",
                ending_loop_mechanism="Satisfied eyebrow-raise nod closing on clean cup/can frame.",
            ),
            ViralReference(
                ref_id="asmr_liquid_death",
                title="Liquid Death High-Contrast Can Cinematography",
                creator_or_brand="Liquid Death",
                style_id="hyper_asmr_bev_food",
                source_url="https://liquiddeath.com",
                public_scale_note="Over 14M social followers and $1.4B brand valuation built on bold visual identity.",
                hook_0_2s="Heavy condensation droplets and dramatic low-end impact reframing mundane water.",
                pacing_transitions="High-contrast theatrical cuts alternating macro condensation with attitude beats.",
                minimal_copy_craft="Poster-grade minimalist headlines; zero clinical nutrition lectures.",
                trust_anti_toy_signal="Cinema-grade art direction and unmistakable metallic surface micro-contrast.",
                ending_loop_mechanism="Dramatic rim-lit hero can hold with memorable graphic silhouette.",
            ),
        ),
    ),
    "product_cinema_fooh": StyleBenchmark(
        style_id="product_cinema_fooh",
        name="3D Product Cinema & FOOH CGI",
        track_summary="Photorealistic Cycles/VFX product choreography, physically grounded Fake Out-Of-Home (FOOH) scale reveals, and crisp cutaway macro engineering.",
        thresholds=StyleThresholds(
            first_motion_s=0.25,
            asl_range_s=(1.6, 3.5),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.32,
            min_dynamic_range_luma=140.0,
            min_micro_contrast=18.0,
            min_text_free_ratio=0.60,
            min_wcag_contrast=6.5,
        ),
        camera_profile={
            "lens_mm": "35mm street handheld (FOOH) or 65-100mm studio orbital macro",
            "movement": "subtle handheld parallax (FOOH) or precision orbital push + match-zoom",
            "depth_of_field": "physically matched focal blur with crisp hero pack edges",
            "framing": "real-world architectural perspective or dark-studio floating hero pedestal",
        },
        lighting_profile={
            "key_to_fill_ratio": "5:1 studio softbox + sharp rim, or HDRI daylight matched to street plate",
            "color_temp_k": "5000K-5600K clean commercial daylight or dramatic amber/cobalt rim",
            "volumetric_haze": "subtle atmospheric depth / backlit dust shafts",
            "rim_light": "specular edge separation along every chamfered box/metal edge",
            "rolloff": "physically based Cycles path-tracing with AgX view transform",
        },
        color_profile={
            "palette_strategy": "true calibrated packaging brand hues against controlled neutral/dark stage",
            "contrast_curve": "high-clarity commercial S-curve with deep shadow contact",
            "saturation_band": "color-accurate hero pack with restrained environment saturation",
            "lut_hint": "commercial_clean",
        },
        audio_profile={
            "lufs_target": -14.0,
            "true_peak_max_dbtp": -1.5,
            "sub_bass_hook_s": 0.05,
            "foley_focus": "grounded street ambience (FOOH) or precision mechanical/whoosh transients",
            "voiceover_policy": "minimal or silent; visual realism drives debate and rewatches",
        },
        cloud_tier_priority=("colab_blender_cycles_gpu", "flow_2k_veo", "comfy_controlnet_depth"),
        references=(
            ViralReference(
                ref_id="fooh_maybelline_tube",
                title="Maybelline London Underground FOOH CGI",
                creator_or_brand="Maybelline New York / Origiful",
                style_id="product_cinema_fooh",
                source_url="https://www.maybelline.com",
                public_scale_note="Over 12M views within hours of launch and tens of millions across global reshares.",
                hook_0_2s="Commuter train pulling into recognizable station wearing surreal oversized lashes.",
                pacing_transitions="Single continuous physical tracking shot following motion arc to payoff.",
                minimal_copy_craft="Zero voiceover or captions needed; visual metaphor delivers product concept instantly.",
                trust_anti_toy_signal="Physically accurate metallic reflections, motion blur, and matched station lighting.",
                ending_loop_mechanism="Train departure cleanly resets empty track perspective for seamless rewatch.",
            ),
            ViralReference(
                ref_id="fooh_jacquemus_paris",
                title="Jacquemus Rolling Le Bambino Paris FOOH",
                creator_or_brand="Jacquemus",
                style_id="product_cinema_fooh",
                source_url="https://www.jacquemus.com",
                public_scale_note="Multi-million-view cross-platform breakthrough establishing modern FOOH grammar.",
                hook_0_2s="Surreal giant leather bag driving like a bus down real Parisian street in frame 1.",
                pacing_transitions="Grounded pedestrian-POV camera track creating 'is this real?' double-take.",
                minimal_copy_craft="Zero ad copy; viewers flood comments debating CGI realism.",
                trust_anti_toy_signal="Matched ground contact shadows, realistic leather sheen, and natural camera shake.",
                ending_loop_mechanism="Cuts right as curiosity peaks, driving immediate replay to inspect seams.",
            ),
            ViralReference(
                ref_id="fooh_dyson_airwrap",
                title="Dyson Airwrap Coanda Airflow Demos",
                creator_or_brand="Dyson",
                style_id="product_cinema_fooh",
                source_url="https://www.dyson.com",
                public_scale_note="#dysonairwrap surpassed 2.9B-4.7B TikTok views supporting $500-$600 price tier.",
                hook_0_2s="Visible aerodynamic Coanda wrap-around physics demonstrated in first second.",
                pacing_transitions="Hook physics -> close-up engineering detail -> authentic user surprise beat.",
                minimal_copy_craft="'Show, Don't Tell' physical proof replaces dense specification sheets.",
                trust_anti_toy_signal="Precision industrial reflections and authentic unedited physical behavior.",
                ending_loop_mechanism="Finished reveal framing crisp industrial silhouette without pushy promos.",
            ),
            ViralReference(
                ref_id="fooh_zack_d_films",
                title="Zack D. Films High-Contrast 3D Macro Cutaways",
                creator_or_brand="Zack D. Films",
                style_id="product_cinema_fooh",
                source_url="https://www.youtube.com/@zackdfilms",
                public_scale_note="Billions of Shorts views and top Tubefilter global Shorts chart rankings.",
                hook_0_2s="High-contrast 3D cutaway anomaly immediately visible at 0.2s.",
                pacing_transitions="Continuous match-zoom depth progression with zero stagnant filler shots.",
                minimal_copy_craft="Visual mechanics remain intelligible even on mute.",
                trust_anti_toy_signal="Clean PBR materials, sharp specular highlights, and tight micro-foley sync.",
                ending_loop_mechanism="Strict 'Don't Sell Past the Close' hard resolve looping directly into hook.",
            ),
        ),
    ),
    "anime_cinematic_cm": StyleBenchmark(
        style_id="anime_cinematic_cm",
        name="Cinematic Anime Commercial (Shinkai / MAPPA Tier)",
        track_summary=(
            "Feature-film anime commercial craft featuring stepped cel-shading, golden-hour Tyndall light shafts, "
            "star specular glints, atmospheric sky depth, and dynamic sakuga pacing."
        ),
        thresholds=StyleThresholds(
            first_motion_s=0.25,
            asl_range_s=(1.2, 2.8),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=145.0,
            min_micro_contrast=17.0,
            min_text_free_ratio=0.55,
            min_wcag_contrast=6.0,
        ),
        camera_profile={
            "lens_mm": "24mm dramatic sky wide + 85mm intimate sunlit macro",
            "movement": "sweeping backlit pan, wind-blown parallax, rapid sakuga cut-in",
            "depth_of_field": "painterly background bokeh with crisp inked foreground cel edges",
            "framing": "sky-dominant rule-of-thirds with luminous lens flare diagonal",
        },
        lighting_profile={
            "key_to_fill_ratio": "high-contrast golden rim backlight with cool cerulean shadow fill",
            "color_temp_k": "3400K sunset gold highlights vs 7500K deep sky shadow bounce",
            "volumetric_haze": "pronounced Tyndall sun shafts, drifting sunlit dust motes, bloom halation",
            "rim_light": "luminous white-gold cel rim line tracing glass, hair, and condensation",
            "rolloff": "luminous anime bloom around specular star highlights",
        },
        color_profile={
            "palette_strategy": "hyper-luminous cobalt sky + warm amber sunset + jewel-tone liquid highlights",
            "contrast_curve": "crisp 3-step cel shadow ramp with lifted luminous atmospheric haze",
            "saturation_band": "rich cinematic anime vibrancy (never flat washed pastel grey)",
            "lut_hint": "cel_vivid",
        },
        audio_profile={
            "lufs_target": -14.0,
            "true_peak_max_dbtp": -1.5,
            "sub_bass_hook_s": 0.08,
            "foley_focus": "crisp wind chime, glass glint, ice drop, and piano/orchestral swell",
            "voiceover_policy": "optional sparse poetic whisper or silent emotional music arc",
        },
        cloud_tier_priority=("colab_blender_cycles_gpu", "comfy_flux_anime_wan", "flow_2k_veo"),
        references=(
            ViralReference(
                ref_id="anime_shinkai_beverage_cm",
                title="CoMix Wave / Makoto Shinkai Beverage Commercial Craft",
                creator_or_brand="CoMix Wave Films Style (Suntory / Z-Kai CM Tradition)",
                style_id="anime_cinematic_cm",
                source_url="https://www.cwfilms.jp",
                public_scale_note="Multi-million-view benchmark Japanese animated commercial shorts celebrated globally.",
                hook_0_2s="Sunburst cloudscape or shimmering water-droplet glass refraction in first second.",
                pacing_transitions="Rapid 1.2-2.2s emotional montage synced to piano transients and wind gusts.",
                minimal_copy_craft="Single poetic vertical/editorial line over expansive painted sky negative space.",
                trust_anti_toy_signal="Multi-layered painted lighting, crisp cel-shadow color shifts, authentic glass glint.",
                ending_loop_mechanism="Luminous sunset product hold fading cleanly on musical resolve.",
            ),
            ViralReference(
                ref_id="anime_pocari_sweat_cm",
                title="Pocari Sweat High-Energy Anime & Youth CM Series",
                creator_or_brand="Otsuka Pocari Sweat Campaigns",
                style_id="anime_cinematic_cm",
                source_url="https://pocarisweat.jp",
                public_scale_note="Flagship seasonal Japanese commercial campaigns routinely drawing millions of organic shares.",
                hook_0_2s="Kinetic forward sprint or splash motion burst breaking static inertia immediately.",
                pacing_transitions="Whip-pan match cuts linking school corridor, sky, and refreshing pour.",
                minimal_copy_craft="Crisp minimal tagline aligned cleanly with sky negative space.",
                trust_anti_toy_signal="Fluid multi-frame key animation, sweeping camera perspective, radiant blue-white palette.",
                ending_loop_mechanism="High-contrast splash freeze resolving into clean brand signature.",
            ),
            ViralReference(
                ref_id="anime_kyoani_backlit_craft",
                title="Kyoto Animation Backlit Everyday Light Craft",
                creator_or_brand="Kyoto Animation Visual Language",
                style_id="anime_cinematic_cm",
                source_url="https://www.kyotoanimation.co.jp",
                public_scale_note="Globally studied benchmark for sunlit glass refraction, dust motes, and micro-acting.",
                hook_0_2s="Afternoon window light scattering through ice glass with delicate eye/hand micro-motion.",
                pacing_transitions="Measured emotional holds punctuated by crisp tactile close-up inserts.",
                minimal_copy_craft="Visual micro-acting replaces expository dialogue.",
                trust_anti_toy_signal="Layered chromatic aberration, soft halation bloom, rich ambient shadow hues.",
                ending_loop_mechanism="Warm calm expression resting in golden light.",
            ),
            ViralReference(
                ref_id="anime_mappa_dynamic_cm",
                title="MAPPA High-Velocity Commercial Action Cinematography",
                creator_or_brand="MAPPA Visual Language",
                style_id="anime_cinematic_cm",
                source_url="https://www.mappa.co.jp",
                public_scale_note="Top-tier anime studio commercial shorts drawing millions of social views per drop.",
                hook_0_2s="Aggressive dynamic camera push with stark shadow silhouettes and impact smear.",
                pacing_transitions="Impact-frame cuts, whip-zooms, and speed-ramped kinetic peaks.",
                minimal_copy_craft="Bold kinetic title hits synced to percussion rather than explanatory paragraphs.",
                trust_anti_toy_signal="Dramatic foreshortening, multi-plane parallax, razor-sharp contrast.",
                ending_loop_mechanism="Snap impact resolve holding crisp silhouette for replay loop.",
            ),
        ),
    ),
    "hd2d_pixel_diorama": StyleBenchmark(
        style_id="hd2d_pixel_diorama",
        name="HD-2D Volumetric Pixel Diorama",
        track_summary=(
            "Octopath / Sea of Stars grade hybrid 3D miniature stages combining authentic tilt-shift shallow "
            "depth of field, warm volumetric god-rays, and razor-sharp pixel-quantized sprite/material palettes."
        ),
        thresholds=StyleThresholds(
            first_motion_s=0.25,
            asl_range_s=(1.8, 3.8),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=135.0,
            min_micro_contrast=20.0,
            min_text_free_ratio=0.55,
            min_wcag_contrast=6.0,
        ),
        camera_profile={
            "lens_mm": "50-85mm tilt-shift miniature diorama lens",
            "movement": "smooth lateral diorama truck, gentle crane reveal, subtle parallax orbit",
            "depth_of_field": "pronounced tilt-shift foreground/background bokeh with tack-sharp mid-plane",
            "framing": "isometric/3-quarter miniature stage with layered depth planes",
        },
        lighting_profile={
            "key_to_fill_ratio": "6:1 warm sunset/lantern key against deep indigo ambient shadows",
            "color_temp_k": "3200K warm lantern/sunset beam vs 6800K shadowed ambient",
            "volumetric_haze": "distinct 3D volumetric light shafts cutting across miniature props",
            "rim_light": "blooming warm specular rim separating crisp pixel edges from dark shadow",
            "rolloff": "3D physical light falloff preserved before final crisp pixel quantization",
        },
        color_profile={
            "palette_strategy": "curated 16/32-bit jewel palette enriched by real 3D warm-cool lighting bounce",
            "contrast_curve": "deep atmospheric contrast preventing muddy low-bit flatness",
            "saturation_band": "rich warm-amber highlights and cool slate shadows",
            "lut_hint": "warm_film",
        },
        audio_profile={
            "lufs_target": -14.2,
            "true_peak_max_dbtp": -1.8,
            "sub_bass_hook_s": 0.08,
            "foley_focus": "tactile wood/glass micro-foley blended with warm orchestral/chiptune texture",
            "voiceover_policy": "optional minimal story title; visual diorama atmosphere leads",
        },
        cloud_tier_priority=("colab_blender_cycles_gpu", "comfy_depth_pixel_lora", "mini3d_hi_bit_cpu"),
        references=(
            ViralReference(
                ref_id="hd2d_octopath_traveler",
                title="Octopath Traveler HD-2D Tilt-Shift Diorama",
                creator_or_brand="Square Enix / Acquire HD-2D",
                style_id="hd2d_pixel_diorama",
                source_url="https://www.square-enix-games.com",
                public_scale_note="Multi-million-selling benchmark defining the modern HD-2D miniature aesthetic.",
                hook_0_2s="Immediate miniature world depth with dramatic tilt-shift bokeh and volumetric sunbeams.",
                pacing_transitions="Smooth diorama glides paired with crisp lighting-time transitions.",
                minimal_copy_craft="Refined serif chapter titles floating cleanly above diorama focal plane.",
                trust_anti_toy_signal="Real 3D physically cast shadows, bloom speculars, and atmospheric depth separating it from flat 2D squares.",
                ending_loop_mechanism="Slow camera drift over glowing miniature scene looping seamlessly.",
            ),
            ViralReference(
                ref_id="hd2d_sea_of_stars",
                title="Sea of Stars Dynamic Lighting Pixel Art",
                creator_or_brand="Sabotage Studio",
                style_id="hd2d_pixel_diorama",
                source_url="https://seaofstarsgame.co",
                public_scale_note="Award-winning indie showcase with millions of viral trailer and clip views.",
                hook_0_2s="Real-time dynamic shadow sweep and glistening water pixel reflections in frame 1.",
                pacing_transitions="Fluid day-to-dusk lighting shifts and crisp parallax camera pans.",
                minimal_copy_craft="Pure visual storytelling through lighting mood and micro-animation.",
                trust_anti_toy_signal="Dynamic per-pixel normal lighting, specular water caustics, and zero flat unlit blocks.",
                ending_loop_mechanism="Campfire/sunset ambient glow holding crisp pixel silhouettes.",
            ),
            ViralReference(
                ref_id="hd2d_triangle_strategy",
                title="Triangle Strategy Volumetric Diorama Stages",
                creator_or_brand="Square Enix / Artdink",
                style_id="hd2d_pixel_diorama",
                source_url="https://www.square-enix-games.com",
                public_scale_note="Critically praised HD-2D showcase clips circulating widely across gaming shorts.",
                hook_0_2s="Elevated isometric diorama reveal with volumetric mist and lantern glow.",
                pacing_transitions="Rotational stage reveals showcasing true 3D height and shadow parallax.",
                minimal_copy_craft="Minimal crisp emblem overlays respecting architectural negative space.",
                trust_anti_toy_signal="Multi-elevation 3D architecture with authentic ambient occlusion and crisp texel density.",
                ending_loop_mechanism="Clean orbital settle framing full illuminated miniature tableau.",
            ),
            ViralReference(
                ref_id="hd2d_live_a_live",
                title="Live A Live HD-2D Light-Shaft Showcase",
                creator_or_brand="Square Enix / historia",
                style_id="hd2d_pixel_diorama",
                source_url="https://www.square-enix-games.com",
                public_scale_note="Widely shared HD-2D transformation clips contrasting flat retro vs volumetric 3D depth.",
                hook_0_2s="Stark contrast between deep shadowed interior and blazing volumetric doorway light.",
                pacing_transitions="Distinct era-palette hard cuts preventing monochrome visual monotony.",
                minimal_copy_craft="Title cards kept brief and high-contrast against dark vignette edges.",
                trust_anti_toy_signal="Physical particle embers, dynamic glow bounce, and calibrated tilt-shift blur.",
                ending_loop_mechanism="Crisp fade-through-light returning to opening silhouette.",
            ),
        ),
    ),
    "kinetic_explainer": StyleBenchmark(
        style_id="kinetic_explainer",
        name="High-Retention Kinetic Visual Explainer",
        track_summary="Pin-and-Zoom spatial storytelling, editorial data graphics, and crisp visual proof cutaways built to hold attention past every 4-second pattern interrupt.",
        thresholds=StyleThresholds(
            first_motion_s=0.25,
            asl_range_s=(1.5, 3.2),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=130.0,
            min_micro_contrast=16.0,
            min_text_free_ratio=0.45,
            min_wcag_contrast=6.5,
        ),
        camera_profile={
            "lens_mm": "35mm editorial medium + spatial macro zoom-in",
            "movement": "Pin-and-Zoom spatial dives, crisp match-cuts, structured grid slides",
            "depth_of_field": "clean separation between subject/diagram and textured backdrop",
            "framing": "magazine-editorial grid with dedicated visual proof zone",
        },
        lighting_profile={
            "key_to_fill_ratio": "3:1 crisp editorial clarity with directional separation",
            "color_temp_k": "5200K neutral daylight clarity",
            "volumetric_haze": "minimal; clarity and graphic contrast take priority",
            "rim_light": "clean edge light separating presenter or 3D diagram from dark/paper ground",
            "rolloff": "crisp high-readability commercial contrast",
        },
        color_profile={
            "palette_strategy": "authoritative editorial ground with 1-2 functional highlight accents",
            "contrast_curve": "clean high-contrast readability curve",
            "saturation_band": "disciplined graphic accents avoiding garish rainbow clutter",
            "lut_hint": "commercial_clean",
        },
        audio_profile={
            "lufs_target": -14.0,
            "true_peak_max_dbtp": -1.5,
            "sub_bass_hook_s": 0.10,
            "foley_focus": "subtle paper, UI click, and spatial whoosh accents synced within 2 frames",
            "voiceover_policy": "crisp paced narration or tight kinetic visual callouts",
        },
        cloud_tier_priority=("colab_blender_cycles_gpu", "flow_2k_veo", "manim_threejs_cpu"),
        references=(
            ViralReference(
                ref_id="exp_cleo_abram",
                title="Cleo Abram Huge If True Pin-and-Zoom Shorts",
                creator_or_brand="Cleo Abram",
                style_id="kinetic_explainer",
                source_url="https://www.youtube.com/@CleoAbram",
                public_scale_note="Multi-million-view tech explainer Shorts benchmark.",
                hook_0_2s="Counter-intuitive visual premise immediately paired with spatial zoom-in.",
                pacing_transitions="Signature Pin-and-Zoom moving from macro object into microscopic mechanism within 3s.",
                minimal_copy_craft="Short high-contrast anchor labels synced to visual reveal rather than dense walls.",
                trust_anti_toy_signal="Magazine-grade lighting, clean motion graphics easing, and real physical props.",
                ending_loop_mechanism="Crisp punchline takeaway closing right on resolution without filler outro.",
            ),
            ViralReference(
                ref_id="exp_kurzgesagt",
                title="Kurzgesagt High-Craft Vector Motion Shorts",
                creator_or_brand="Kurzgesagt",
                style_id="kinetic_explainer",
                source_url="https://www.youtube.com/@kurzgesagt",
                public_scale_note="Over 23M subscribers and billions of views on high-density visual science films.",
                hook_0_2s="Scale-contrast visual metaphor appearing instantly in rich layered palette.",
                pacing_transitions="Continuous morphing transitions and rhythmic scale shifts every 2-3s.",
                minimal_copy_craft="Diagrams carry conceptual load; text stays minimal and strictly legible.",
                trust_anti_toy_signal="Rich shading gradients, meticulous color harmony, and purposeful kinetic easing.",
                ending_loop_mechanism="Clean visual callback closing conceptual arc cleanly.",
            ),
            ViralReference(
                ref_id="exp_vox_editorial",
                title="Vox Editorial Data & Visual Journalism",
                creator_or_brand="Vox",
                style_id="kinetic_explainer",
                source_url="https://www.youtube.com/@Vox",
                public_scale_note="Over 12M subscribers setting the global standard for editorial explainer grammar.",
                hook_0_2s="Tangible visual anomaly highlighted on archival/real footage within 1.5s.",
                pacing_transitions="Paper-texture overlays, crisp highlight reveals, and structured chapter cards.",
                minimal_copy_craft="Newspaper-grade typographic hierarchy with generous margin breathing room.",
                trust_anti_toy_signal="Tactile grain, disciplined yellow/charcoal editorial palette, verified visual evidence.",
                ending_loop_mechanism="Concise thesis resolve without generic subscribe begging.",
            ),
            ViralReference(
                ref_id="exp_veritasium",
                title="Veritasium Cognitive-Dissonance Openers",
                creator_or_brand="Veritasium",
                style_id="kinetic_explainer",
                source_url="https://www.youtube.com/@veritasium",
                public_scale_note="Billions of cumulative views built on curiosity-gap physics demonstrations.",
                hook_0_2s="Physical apparatus behaving against viewer intuition in the opening 2 seconds.",
                pacing_transitions="Alternates real-world experiment cutaways with clean 3D explanatory models.",
                minimal_copy_craft="Single razor-sharp question frames the entire visual test.",
                trust_anti_toy_signal="Real physical demonstration footage paired with high-contrast visual proof.",
                ending_loop_mechanism="Verifies intuition right at close, leaving a strong share impulse.",
            ),
        ),
    ),
    "silent_hook_twist": StyleBenchmark(
        style_id="silent_hook_twist",
        name="Silent Visual Hook & Narrative Twist",
        track_summary="Dialogue-free micro-drama and physical visual comedy engineered for 0.5s conflict hooks, expressive acting contrast, and high-replay payoff twists.",
        thresholds=StyleThresholds(
            first_motion_s=0.20,
            asl_range_s=(1.2, 2.8),
            min_distinct_transitions=3,
            max_repeat_shot_ratio=0.35,
            min_dynamic_range_luma=130.0,
            min_micro_contrast=15.0,
            min_text_free_ratio=0.60,
            min_wcag_contrast=6.0,
        ),
        camera_profile={
            "lens_mm": "28-35mm wide physical action + 85mm deadpan reaction close-up",
            "movement": "locked frame for physical comedy contrast or snap whip-pan to reveal",
            "depth_of_field": "deep-to-medium clarity so props and facial micro-expressions read instantly",
            "framing": "clear silhouette staging with zero visual clutter behind actor",
        },
        lighting_profile={
            "key_to_fill_ratio": "3:1 to 4:1 clean natural daylight or crisp office contrast",
            "color_temp_k": "4800K-5600K believable everyday daylight",
            "volumetric_haze": "minimal; crisp readability of facial micro-expressions first",
            "rim_light": "clean separation keeping subject silhouette crisp against room background",
            "rolloff": "natural cinematic skin-tone rolloff",
        },
        color_profile={
            "palette_strategy": "grounded relatable everyday environment with hero prop pop",
            "contrast_curve": "clean filmic contrast keeping faces luminous and crisp",
            "saturation_band": "naturalistic cinema tones",
            "lut_hint": "warm_film",
        },
        audio_profile={
            "lufs_target": -14.0,
            "true_peak_max_dbtp": -1.5,
            "sub_bass_hook_s": 0.05,
            "foley_focus": "punchy physical contact SFX synced within 2 frames of action peaks",
            "voiceover_policy": "zero spoken dialogue; body language and visual irony carry 100%",
        },
        cloud_tier_priority=("flow_2k_veo", "colab_blender_cycles_gpu", "comfy_wan_i2v"),
        references=(
            ViralReference(
                ref_id="twist_daniel_labelle",
                title="Daniel LaBelle Physical Comedy Shorts",
                creator_or_brand="Daniel LaBelle",
                style_id="silent_hook_twist",
                source_url="https://www.youtube.com/@DanielLaBelle",
                public_scale_note="Multiple dialogue-free YouTube Shorts exceeding 1B-1.5B views.",
                hook_0_2s="Immediate physical burst of absurd everyday motion within 0.5 seconds.",
                pacing_transitions="Beat-sharp action hard cuts escalating kinetic contrast every 1.5s.",
                minimal_copy_craft="Zero dialogue and zero explanatory text; universally readable silently.",
                trust_anti_toy_signal="Real physical staging, crisp lighting, and razor-timed movement choreography.",
                ending_loop_mechanism="Unexpected physical payoff cutting hard on peak punchline for replay.",
            ),
            ViralReference(
                ref_id="twist_khaby_lame",
                title="Khaby Lame Silent Friction-to-Simple Reversal",
                creator_or_brand="Khaby Lame",
                style_id="silent_hook_twist",
                source_url="https://en.wikipedia.org/wiki/Khaby_Lame",
                public_scale_note="Most-followed TikTok creator globally with multi-billion silent short views.",
                hook_0_2s="Immediately displays frustrating overcomplicated routine in first 1.5s.",
                pacing_transitions="Clean friction-to-solution hard cut without wasted transition fluff.",
                minimal_copy_craft="Zero words; deadpan expression and simple gesture seal the point.",
                trust_anti_toy_signal="Unpretentious authentic framing and honest visual contrast.",
                ending_loop_mechanism="Iconic calm hand-gesture visual hammer staying memorable after swipe.",
            ),
            ViralReference(
                ref_id="twist_duolingo_scrub_daddy",
                title="Duolingo x Scrub Daddy Brand Reversal Shorts",
                creator_or_brand="Duolingo & Scrub Daddy",
                style_id="silent_hook_twist",
                source_url="https://ads.tiktok.com",
                public_scale_note="Single crossover short >13M views; regional series >34M impressions with 11%-19% engagement.",
                hook_0_2s="Familiar workplace/everyday expectation disrupted by an unexpected visual cue at 0.5s.",
                pacing_transitions="3-act tension buildup reserving brand hero payoff for the comedic twist.",
                minimal_copy_craft="Sparse situational captions; comedic acting drives comments and shares.",
                trust_anti_toy_signal="Self-aware anti-ad pacing that respects viewer entertainment first.",
                ending_loop_mechanism="Hard cut at twist peak triggering comment-section debate and replay.",
            ),
            ViralReference(
                ref_id="twist_zach_king",
                title="Zach King Match-Cut Visual Illusion Shorts",
                creator_or_brand="Zach King",
                style_id="silent_hook_twist",
                source_url="https://www.youtube.com/@ZachKing",
                public_scale_note="Billions of cross-platform views including record-setting TikTok viral illusions.",
                hook_0_2s="Ordinary physical action framed cleanly to set up visual expectation in 1s.",
                pacing_transitions="Frame-exact match cuts turning everyday props into impossible transitions.",
                minimal_copy_craft="Zero text explanation; visual surprise forces immediate rewind.",
                trust_anti_toy_signal="Matched camera lighting, shadows, and clean continuity across every cut seam.",
                ending_loop_mechanism="Visual reveal loops seamlessly back to starting frame for >100% watch time.",
            ),
        ),
    ),
}

STYLE_BENCHMARK_ALIASES: dict[str, str] = {
    "luxury": "luxury_editorial",
    "editorial": "luxury_editorial",
    "quiet_luxury": "luxury_editorial",
    "asmr": "hyper_asmr_bev_food",
    "beverage": "hyper_asmr_bev_food",
    "food_asmr": "hyper_asmr_bev_food",
    "fooh": "product_cinema_fooh",
    "product_3d": "product_cinema_fooh",
    "product_cinema": "product_cinema_fooh",
    "anime": "anime_cinematic_cm",
    "shinkai": "anime_cinematic_cm",
    "mappa": "anime_cinematic_cm",
    "hd2d": "hd2d_pixel_diorama",
    "pixel_diorama": "hd2d_pixel_diorama",
    "octopath": "hd2d_pixel_diorama",
    "explainer": "kinetic_explainer",
    "pin_and_zoom": "kinetic_explainer",
    "silent_twist": "silent_hook_twist",
    "micro_drama": "silent_hook_twist",
}


def get_style_benchmark(style_id: str) -> StyleBenchmark:
    """Resolve a canonical style benchmark or alias; raise ValueError on unknown id."""
    key = style_id.strip().lower().replace("-", "_").replace(" ", "_")
    key = STYLE_BENCHMARK_ALIASES.get(key, key)
    if key not in STYLE_BENCHMARKS:
        valid = ", ".join(sorted(STYLE_BENCHMARKS))
        raise ValueError(f"unknown benchmark style {style_id!r}; expected one of: {valid}")
    return STYLE_BENCHMARKS[key]


def list_style_benchmarks() -> list[StyleBenchmark]:
    """Return all 7 canonical style benchmarks in stable declaration order."""
    return list(STYLE_BENCHMARKS.values())


def list_all_references() -> list[ViralReference]:
    """Return all publicly verifiable viral references across all tracks."""
    refs: list[ViralReference] = []
    for bench in STYLE_BENCHMARKS.values():
        refs.extend(bench.references)
    return refs


def benchmark_summary(style_id: str) -> dict[str, Any]:
    """Return a clean JSON-serializable summary for one benchmark track."""
    bench = get_style_benchmark(style_id)
    out = bench.to_dict()
    out["forecast"] = {
        "status": "UNVERIFIED",
        "note": "Benchmarks measure structural and photographic craft parity; real reach requires live A/B testing.",
    }
    return out
