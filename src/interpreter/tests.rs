use crate::interpreter::GraphBuilder;
use crate::plan::Plan;
use ffmpeg_next::Rational;
#[test]
fn project_setup() {
    let builder = GraphBuilder::new();
    let (o, p) = builder.build(r#"PROJECT(width=1920, height=1080, fps=30); l1 = LOAD(file="vid1.mp4"); OUTPUT(file="temp.mp4", input=l1);"#.to_string());
    assert!(p.fps == Rational(30, 1) && p.width == 1920 && p.height == 1080);
}

#[test]
fn test1() {
    let builder = GraphBuilder::new();
    let (o, c) = builder.build(
        r#"
        PROJECT(width=1920, height=1080, fps=30);
        l1=LOAD(file="vid1.mp4");
        l2=LOAD(file="vid2.mp4");
        t1=TRIM(input=l1, start=10, end=15);
        cr1=CROP(input=l2, left_x=9, left_y=90, right_x=15, right_y=140);
        c1=PANCAKE(bottom=t1, top=cr1);
        OUTPUT(file="temp.mp4", input=c1);
    "#
        .to_string(),
    );
    if let Plan::Output {
        file,
        input,
        config,
        ..
    } = &*o
    {
        assert!(*config == c);
        assert!(file == "temp.mp4");
        assert!(matches!(**input, Plan::Pancake { .. }))
    } else {
        panic!();
    }
}
