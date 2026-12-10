/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <mitkTPointTool3D.h>

#include <mitkImagePixelWriteAccessor.h>
#include <mitkITKImageImport.h>
#include <mitkLabelSetImage.h>
#include <mitkLabelSetImageHelper.h>
#include <mitkStandaloneDataStorage.h>
#include <mitkTestFixture.h>
#include <mitkTestingMacros.h>
#include <mitkToolManager.h>

#include <itkImage.h>
#include <itkImageRegionIterator.h>

class mitkTPointTool3DTestSuite : public mitk::TestFixture
{
  CPPUNIT_TEST_SUITE(mitkTPointTool3DTestSuite);
  MITK_TEST(UpdatePreview_DefaultSettings_CreatesMaskLabel);
  MITK_TEST(UpdatePreview_RegionDilationAndBackground_CreatesTwoLabels);
  CPPUNIT_TEST_SUITE_END();

private:
  mitk::DataStorage::Pointer m_DataStorage;
  mitk::ToolManager::Pointer m_ToolManager;
  mitk::MultiLabelSegmentation::Pointer m_Segmentation;
  mitk::Label::PixelType m_RegionLabelValue = 0;

  mitk::TPointTool3D* ActivateTool()
  {
    const auto toolId = m_ToolManager->GetToolIdByToolType<mitk::TPointTool3D>();
    CPPUNIT_ASSERT(toolId >= 0);
    m_ToolManager->ActivateTool(toolId);
    auto tool = dynamic_cast<mitk::TPointTool3D*>(m_ToolManager->GetActiveTool());
    CPPUNIT_ASSERT(nullptr != tool);
    return tool;
  }

public:
  void setUp() override
  {
    // 40 x 40 image: zero border, a log-like falling background and a few bright spots.
    using ItkImageType = itk::Image<float, 3>;
    ItkImageType::SizeType size = { { 40, 40, 1 } };
    auto itkImage = ItkImageType::New();
    itkImage->SetRegions(ItkImageType::RegionType(size));
    itkImage->Allocate();
    unsigned int counter = 0;
    for (itk::ImageRegionIterator<ItkImageType> it(itkImage, itkImage->GetLargestPossibleRegion()); !it.IsAtEnd(); ++it, ++counter)
    {
      const auto index = it.GetIndex();
      if (index[0] < 2 || index[1] < 2)
        it.Set(0.0f);
      else if (counter % 97 == 0)
        it.Set(50.0f + counter % 7);
      else
        it.Set(1.0f + static_cast<float>((counter * 7919) % 100) * static_cast<float>((counter * 104729) % 100) / 1000.0f);
    }
    auto image = mitk::GrabItkImageMemory(itkImage);

    auto imageNode = mitk::DataNode::New();
    imageNode->SetData(image);
    imageNode->SetName("image");

    m_Segmentation = mitk::MultiLabelSegmentation::New();
    m_Segmentation->Initialize(image);
    auto label = mitk::LabelSetImageHelper::CreateNewLabel(m_Segmentation, "Region");
    m_RegionLabelValue = m_Segmentation->AddLabel(label, 0)->GetValue();
    {
      mitk::ImagePixelWriteAccessor<mitk::Label::PixelType, 3> accessor(m_Segmentation->GetGroupImage(0));
      for (itk::IndexValueType y = 0; y < 40; ++y)
        for (itk::IndexValueType x = 0; x < 20; ++x)
          accessor.SetPixelByIndex({ { x, y, 0 } }, m_RegionLabelValue);
    }

    auto segmentationNode = mitk::DataNode::New();
    segmentationNode->SetData(m_Segmentation);
    segmentationNode->SetName("segmentation");

    m_DataStorage = mitk::StandaloneDataStorage::New();
    m_DataStorage->Add(imageNode);
    m_DataStorage->Add(segmentationNode, imageNode);

    m_ToolManager = mitk::ToolManager::New(m_DataStorage);
    m_ToolManager->InitializeTools();
    m_ToolManager->RegisterClient();
    m_ToolManager->SetReferenceData(imageNode);
    m_ToolManager->SetWorkingData(segmentationNode);
  }

  void tearDown() override
  {
    m_ToolManager->ActivateTool(-1);
    m_ToolManager = nullptr;
    m_Segmentation = nullptr;
    m_DataStorage = nullptr;
  }

  void UpdatePreview_DefaultSettings_CreatesMaskLabel()
  {
    auto tool = this->ActivateTool();
    tool->UpdatePreview();

    CPPUNIT_ASSERT(nullptr != tool->GetLastFilter());
    CPPUNIT_ASSERT_EQUAL(std::size_t(1), tool->GetPreviewSegmentation()->GetAllLabelValues().size());
  }

  void UpdatePreview_RegionDilationAndBackground_CreatesTwoLabels()
  {
    auto tool = this->ActivateTool();
    tool->SetRegionLabel(m_RegionLabelValue);
    tool->SetDilationRadius(1);
    tool->SetCreateBackground(true);
    tool->UpdatePreview();

    CPPUNIT_ASSERT(nullptr != tool->GetLastFilter());
    CPPUNIT_ASSERT_EQUAL(std::size_t(2), tool->GetPreviewSegmentation()->GetAllLabelValues().size());
    CPPUNIT_ASSERT(tool->GetLastFilter()->GetNumberOfRegionPixels() <= 20u * 40u);
  }
};

MITK_TEST_SUITE_REGISTRATION(mitkTPointTool3D)
