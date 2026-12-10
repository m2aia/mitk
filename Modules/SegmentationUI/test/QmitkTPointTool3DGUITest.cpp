/*============================================================================

The Medical Imaging Interaction Toolkit (MITK)

Copyright (c) German Cancer Research Center (DKFZ)
All rights reserved.

Use of this source code is governed by a 3-clause BSD license that can be
found in the LICENSE file.

============================================================================*/

#include <QmitkTPointTool3DGUI.h>

#include "QmitkTestQApplication.h"

#include <mitkITKImageImport.h>
#include <mitkImagePixelWriteAccessor.h>
#include <mitkLabelSetImage.h>
#include <mitkLabelSetImageHelper.h>
#include <mitkStandaloneDataStorage.h>
#include <mitkTPointTool3D.h>
#include <mitkTestFixture.h>
#include <mitkTestingMacros.h>
#include <mitkToolManager.h>

#include <itkImage.h>
#include <itkImageRegionIterator.h>

#include <QComboBox>
#include <QPushButton>

class QmitkTPointTool3DGUITestSuite : public mitk::TestFixture
{
  CPPUNIT_TEST_SUITE(QmitkTPointTool3DGUITestSuite);
  MITK_TEST(Preview_WholeImage_DoesNotCrash);
  MITK_TEST(Preview_RegionLabel_DoesNotCrash);
  CPPUNIT_TEST_SUITE_END();

private:
  mitk::DataStorage::Pointer m_DataStorage;
  mitk::ToolManager::Pointer m_ToolManager;
  QmitkTPointTool3DGUI::Pointer m_GUI;

public:
  void setUp() override
  {
    EnsureQApplication();

    using ItkImageType = itk::Image<float, 3>;
    ItkImageType::SizeType size = { { 40, 40, 1 } };
    auto itkImage = ItkImageType::New();
    itkImage->SetRegions(ItkImageType::RegionType(size));
    itkImage->Allocate();
    unsigned int counter = 0;
    for (itk::ImageRegionIterator<ItkImageType> it(itkImage, itkImage->GetLargestPossibleRegion()); !it.IsAtEnd(); ++it, ++counter)
    {
      if (counter % 97 == 0)
        it.Set(50.0f + counter % 7);
      else
        it.Set(1.0f + static_cast<float>((counter * 7919) % 100) * static_cast<float>((counter * 104729) % 100) / 1000.0f);
    }
    auto image = mitk::GrabItkImageMemory(itkImage);

    auto imageNode = mitk::DataNode::New();
    imageNode->SetData(image);

    auto segmentation = mitk::MultiLabelSegmentation::New();
    segmentation->Initialize(image);
    const auto regionValue = segmentation->AddLabel(mitk::LabelSetImageHelper::CreateNewLabel(segmentation, "Region"), 0)->GetValue();
    {
      mitk::ImagePixelWriteAccessor<mitk::Label::PixelType, 3> accessor(segmentation->GetGroupImage(0));
      for (itk::IndexValueType y = 0; y < 40; ++y)
        for (itk::IndexValueType x = 0; x < 20; ++x)
          accessor.SetPixelByIndex({ { x, y, 0 } }, regionValue);
    }
    auto segmentationNode = mitk::DataNode::New();
    segmentationNode->SetData(segmentation);

    m_DataStorage = mitk::StandaloneDataStorage::New();
    m_DataStorage->Add(imageNode);
    m_DataStorage->Add(segmentationNode, imageNode);

    m_ToolManager = mitk::ToolManager::New(m_DataStorage);
    m_ToolManager->InitializeTools();
    m_ToolManager->RegisterClient();
    m_ToolManager->SetReferenceData(imageNode);
    m_ToolManager->SetWorkingData(segmentationNode);
    m_ToolManager->ActivateTool(m_ToolManager->GetToolIdByToolType<mitk::TPointTool3D>());
    CPPUNIT_ASSERT(nullptr != m_ToolManager->GetActiveTool());

    m_GUI = QmitkTPointTool3DGUI::New();
    m_GUI->SetTool(m_ToolManager->GetActiveTool());
  }

  void tearDown() override
  {
    m_GUI = nullptr;
    m_ToolManager->ActivateTool(-1);
    m_ToolManager = nullptr;
    m_DataStorage = nullptr;
  }

  void Preview_WholeImage_DoesNotCrash()
  {
    m_GUI->findChild<QPushButton*>("previewButton")->click();

    auto tool = dynamic_cast<mitk::TPointTool3D*>(m_ToolManager->GetActiveTool());
    CPPUNIT_ASSERT(nullptr != tool->GetLastFilter());
  }

  void Preview_RegionLabel_DoesNotCrash()
  {
    auto regionComboBox = m_GUI->findChild<QComboBox*>("regionComboBox");
    CPPUNIT_ASSERT_EQUAL(2, regionComboBox->count());
    regionComboBox->setCurrentIndex(1);

    m_GUI->findChild<QPushButton*>("previewButton")->click();

    auto tool = dynamic_cast<mitk::TPointTool3D*>(m_ToolManager->GetActiveTool());
    CPPUNIT_ASSERT(nullptr != tool->GetLastFilter());
    CPPUNIT_ASSERT_EQUAL(std::size_t(800), tool->GetLastFilter()->GetNumberOfRegionPixels());
  }
};

MITK_TEST_SUITE_REGISTRATION(QmitkTPointTool3DGUI)
