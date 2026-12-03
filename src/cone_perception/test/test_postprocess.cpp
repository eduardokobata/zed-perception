#include <gtest/gtest.h>

#include <vector>

#include "cone_perception/inference/postprocess.hpp"

using namespace cone_perception;
using namespace cone_perception::postprocess;

TEST(Letterbox, Hd720IntoSquare1280) {
  const auto lb = makeLetterbox(1280, 720, 1280, 1280);
  EXPECT_FLOAT_EQ(lb.gain, 1.f);
  EXPECT_EQ(lb.new_w, 1280);
  EXPECT_EQ(lb.new_h, 720);
  EXPECT_EQ(lb.pad_left, 0);
  EXPECT_EQ(lb.pad_top, 280);
}

TEST(Letterbox, Hd720IntoRect736x1280) {
  const auto lb = makeLetterbox(1280, 720, 1280, 736);
  EXPECT_EQ(lb.pad_top, 8);
  EXPECT_EQ(lb.pad_left, 0);
}

TEST(Letterbox, DownscaleTo640) {
  const auto lb = makeLetterbox(1280, 720, 640, 640);
  EXPECT_FLOAT_EQ(lb.gain, 0.5f);
  EXPECT_EQ(lb.new_h, 360);
  EXPECT_EQ(lb.pad_top, 140);
}

TEST(Nms, SuppressesSameClassKeepsOtherClass) {
  const auto lb = makeLetterbox(1280, 720, 1280, 1280);
  std::vector<Candidate> c = {
      {100, 380, 200, 480, 0.9f, 0},
      {102, 382, 202, 482, 0.8f, 0},
      {102, 382, 202, 482, 0.7f, 1},
      {600, 600, 700, 700, 0.5f, 0},
  };
  std::vector<Detection> out;
  nmsAndRescale(c, lb, 0.7f, 300, out);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_FLOAT_EQ(out[0].score, 0.9f);
  EXPECT_FLOAT_EQ(out[1].score, 0.7f);
  EXPECT_FLOAT_EQ(out[2].score, 0.5f);
  EXPECT_FLOAT_EQ(out[0].y1, 100.f);
  EXPECT_FLOAT_EQ(out[0].y2, 200.f);
}

TEST(Nms, ClampsToSourceImageAndHonoursMaxDet) {
  const auto lb = makeLetterbox(1280, 720, 1280, 1280);
  std::vector<Candidate> c = {{-50, 270, 20, 300, 0.9f, 0}, {500, 500, 510, 510, 0.8f, 0}};
  std::vector<Detection> out;
  nmsAndRescale(c, lb, 0.7f, 1, out);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_FLOAT_EQ(out[0].x1, 0.f);
  EXPECT_FLOAT_EQ(out[0].y1, 0.f);
}

TEST(ExpandAndClamp, MatchesPythonRule) {
  Detection d;
  d.x1 = 100; d.y1 = 100; d.x2 = 200; d.y2 = 200;
  const auto b = expandAndClamp(d, 0.05, 1280, 720);
  EXPECT_EQ(b.x1, 95u);  EXPECT_EQ(b.y1, 95u);
  EXPECT_EQ(b.x2, 205u); EXPECT_EQ(b.y2, 205u);
}

TEST(ExpandAndClamp, ClampsToLastPixel) {
  Detection d;
  d.x1 = -10; d.y1 = 700; d.x2 = 1280; d.y2 = 720;
  const auto b = expandAndClamp(d, 0.05, 1280, 720);
  EXPECT_EQ(b.x1, 0u);
  EXPECT_EQ(b.x2, 1279u);
  EXPECT_EQ(b.y2, 719u);
}

TEST(ExpandAndClamp, BankersRounding) {
  Detection d;
  d.x1 = 100; d.y1 = 100; d.x2 = 150; d.y2 = 150;
  const auto b = expandAndClamp(d, 0.05, 1280, 720);
  EXPECT_EQ(b.x1, 98u);
  EXPECT_EQ(b.x2, 152u);
}
